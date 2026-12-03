"""Concrete benchmark-selected scenarios; model widths come from pinned config."""
import json
from pathlib import Path


def attention_indices(case):
    """Causal/window-valid synthetic indices, not measured Indexer selections."""
    s, o = case['shapes'], case['options']
    rows = []
    for qi in range(s['m']):
        pos = qi if o['stage'] == 'prefill' else o['context_length'] - 1
        if o['stage'] == 'prefill':
            start = max(0, pos-o['window']+1)
            row = [start+i if start+i <= pos else -1 for i in range(o['window_slots'])]
        else:
            row = [(pos+1+i) % o['window'] for i in range(o['window_slots'])]
            row = [i if i <= pos else -1 for i in row]
        if o['ratio']:
            visible = (pos+1)//o['ratio']
            count = min(o['index_topk'], visible)
            chosen = list(range(visible-count, visible))
            row += [o['window_storage']+i for i in chosen]
            row += [-1]*(s['topk']-len(row))
        assert len(row) == s['topk'] and all(-1 <= i < s['n'] for i in row)
        rows.append(row)
    return [[row[:] for row in rows] for _ in range(s['b'])]


def important_cases():
    cfg = json.loads((Path(__file__).parent / 'source/config.json').read_text())
    d, f, q = cfg['dim'], cfg['moe_inter_dim'], cfg['q_lora_rank']
    h, hd, hc = cfg['n_heads'], cfg['head_dim'], cfg['hc_mult']
    cases = []

    def add(name, family, shapes, category, source, **options):
        cases.append(dict(name=name, family=family, shapes=shapes, options=options,
                          group=category, source_symbol=source,
                          backend='pytorch_model' if family == 'pytorch_model' else 'tilelang',
                          shape_origin='official model widths; benchmark-selected batch/tokens/context; TP=1',
                          input_origin='deterministic synthetic inputs; no model weights required'))

    # Two sizes keep the full model widths while varying occupancy. These are
    # isolated operators, not a claim that all experts receive T tokens together.
    for m in (32, 256):
        for label, kind, n, k, source in (
            ('q_a', 'fp8', q, d, 'Attention.wq_a'),
            ('q_b', 'fp8', h*hd, q, 'Attention.wq_b'),
            ('window_kv', 'fp8', hd, d, 'Attention.wkv'),
            ('o_b', 'fp8', d, cfg['o_groups']*cfg['o_lora_rank'], 'Attention.wo_b'),
            ('index_q', 'fp8', cfg['index_n_heads']*cfg['index_head_dim'], q, 'Indexer.wq_b'),
            ('expert_gate', 'fp4', f, d, 'Expert.w1'),
            ('expert_up', 'fp4', f, d, 'Expert.w3'),
            ('expert_down', 'fp4', d, f, 'Expert.w2'),
            ('shared_gate', 'fp8', f, d, 'MoE.shared_experts.w1'),
            ('shared_up', 'fp8', f, d, 'MoE.shared_experts.w3'),
            ('shared_down', 'fp8', d, f, 'MoE.shared_experts.w2')):
            add(f'{label}_t{m}', kind+'_gemm_kernel', dict(M=m,N=n,K=k), 'gemm', source, group=32)
        for label, n in (('hidden',d),('q_latent',q),('expert_inter',f),('o_latent',8192)):
            add(f'quant_{label}_t{m}', 'act_quant_kernel', dict(M=m,N=n), 'quant', 'linear/act_quant',
                group=32,inplace=False,scale='float8_e8m0fnu')
        for label, family, n, group, scale in (
            ('kv_fp8', 'act_quant_kernel', hd,32,'float8_e8m0fnu'),
            ('o_fp8', 'act_quant_kernel', h*hd//cfg['o_groups'],32,'float8_e8m0fnu'),
            ('index_fp4','fp4_quant_kernel',cfg['index_head_dim'],32,'float8_e8m0fnu'),
            ('latent_fp4','fp4_quant_kernel',hd,16,'float8_e4m3')):
            rows = m*cfg['o_groups'] if label == 'o_fp8' else m
            add(f'qdq_{label}_t{m}',family,dict(M=rows,N=n),'quant','Attention/Indexer QDQ',
                group=group,inplace=True,scale=scale)
        add(f'sinkhorn_t{m}','hc_split_sinkhorn_kernel',dict(n=m,hc=hc),'mhc','hc_split_sinkhorn',
            iters=cfg['hc_sinkhorn_iters'],eps=cfg['hc_eps'])
        for label, n in (('hidden',d),('q_latent',q),('kv',hd),('index',cfg['index_head_dim'])):
            add(f'rmsnorm_{label}_t{m}','pytorch_model',dict(T=m,D=n),'norm','RMSNorm.forward',op='rmsnorm')
        for op, group, symbol in (
            ('mhc_pre','mhc','Block.hc_pre'),('mhc_post','mhc','Block.hc_post'),
            ('mhc_project','mhc','Block.hc_mixes (prefix before Sinkhorn)'),
            ('router','moe','Gate.forward'),('swiglu','moe','Expert.forward (between projections)'),
            ('moe_combine','moe','MoE.forward (expert accumulation and shared addition)'),
            ('index_k','index','Indexer.wk'),('index_weights','index','Indexer.weights_proj'),
            ('index_score','index','Indexer.forward (einsum/ReLU/weighted head sum)'),
            ('index_topk','index','Indexer.forward (topk/sort)'),
            ('candidate_select','index','select_candidate_blocks'),
            ('o_grouped','gemm','Attention.forward (wo_a einsum)'),
            ('compress_r1','compress','Compressor.forward'),('compress_r2','compress','Compressor.forward')):
            add(f'{op}_t{m}','pytorch_model',dict(T=m,D=d),'model' if group is None else group,symbol,op=op)
    # Correct logical storage/index relationships, rather than arbitrary n=8192
    # for both window and compressed attention.
    for b, s, length, stage in ((1,128,128,'prefill'),(1,1,8192,'decode'),(8,1,8192,'decode')):
        for ratio in (0,1,2):
            window_n = s if stage == 'prefill' else cfg['window_size']
            window_j = min(s,cfg['window_size']) if stage == 'prefill' else cfg['window_size']
            compressed = length//ratio if ratio else 0
            j = window_j + min(cfg['index_topk'],compressed)
            add(f'attn_{stage}_b{b}_s{s}_l{length}_r{ratio}', 'sparse_attn_kernel',
                dict(b=b,m=s,n=window_n+compressed,h=h,d=hd,topk=j),'attention','sparse_attn_kernel',
                pattern='model_positions',stage=stage,context_length=length,ratio=ratio,
                window=cfg['window_size'],window_storage=window_n,window_slots=window_j,
                index_topk=cfg['index_topk'])
    for case in cases:
        if case['backend'] != 'pytorch_model':
            continue
        n = case['shapes']['T']
        op = case['options']['op']
        details = {
            'rmsnorm': {'input':[n,case['shapes']['D']]},
            'mhc_pre': {'residual':[n,4,d],'mix':[n,4],'output':[n,d]},
            'mhc_post': {'sublayer':[n,d],'residual':[n,4,d],'comb':[n,4,4],'output':[n,4,d]},
            'mhc_project': {'gemm_mnk':[n,24,4*d],'statistic_input':[n,4*d]},
            'router': {'gemm_mnk':[n,384,d],'scores':[n,384],'topk':[n,6]},
            'swiglu': {'gate':[n,f],'up':[n,f],'route_weights':[n,1]},
            'moe_combine': {'route_ids':[n,6],'expert_outputs':[n,6,d],'shared_output':[n,d]},
            'o_grouped': {'groups':8,'gemm_mnk_per_group':[n,1024,4096]},
            'compress_r1': {'input':[1,n,d],'output':[1,n,hd],'ratio':1},
            'compress_r2': {'input':[1,n,d],'output':[1,n//2,hd],'ratio':2},
            'index_k': {'gemm_mnk':[n,128,512]},
            'index_weights': {'gemm_mnk':[n,32,d]},
            'index_score': {'q':[n,32,128],'k':[4096,128],'output':[n,4096]},
            'index_topk': {'scores':[n,4096],'indices':[n,512]},
            'candidate_select': {'scores':[n,32768],'block_size':8,'selected_blocks':2048},
        }
        case['logical_shapes'] = details[op]
    return cases
