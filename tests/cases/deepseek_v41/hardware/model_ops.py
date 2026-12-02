"""Isolated official PyTorch operations; no substitute TileLang implementation.

The selected definitions are read from pinned model.py using AST so importing
them does not import the tokenizer, vision stack, or allocate a complete model.
Methods retain their bodies except the explicitly recorded hc_mixes prefix.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).parent / 'source'


def definitions():
    import torch
    import torch.nn.functional as F
    tree = ast.parse((SOURCE/'model.py').read_text(encoding='utf-8'))
    selected = []
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name=='select_candidate_blocks':
            selected.append(node)
        if isinstance(node, ast.ClassDef) and node.name in ('RMSNorm','Compressor','Gate'):
            selected.append(node)
        if isinstance(node, ast.ClassDef) and node.name in ('Block','Expert'):
            for method in node.body:
                if not isinstance(method, ast.FunctionDef):
                    continue
                if node.name == 'Block' and method.name in ('hc_pre','hc_post','hc_mixes'):
                    if method.name == 'hc_mixes':
                        # Isolate the official statistics/projection prefix.
                        # Sinkhorn is measured separately by its TileLang kernel.
                        assert isinstance(method.body[-1], ast.Return)
                        assert isinstance(method.body[-1].value, ast.Call)
                        assert method.body[-1].value.func.id == 'hc_split_sinkhorn'
                        method.body[-1] = ast.Return(value=ast.Name(id='mixes',ctx=ast.Load()))
                    selected.append(method)
                elif node.name == 'Expert' and method.name == 'forward':
                    method.name = 'expert_activation'
                    selected.append(method)
    module = ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*selected],type_ignores=[])
    ast.fix_missing_locations(module)

    def linear_layer(k, n, dtype=None):
        # Compressor explicitly requests BF16/FP32 and bias=False in official
        # Linear. No quantized Linear or model-wide default is replaced here.
        if dtype not in (torch.bfloat16,torch.float32):
            raise ValueError('native harness only supports explicit Compressor dtypes')
        return torch.nn.Linear(k,n,bias=False,dtype=dtype)

    env = dict(torch=torch,nn=torch.nn,F=F,Linear=linear_layer,linear=F.linear)
    exec(compile(module,str(SOURCE/'model.py'),'exec'),env)
    return env


def make_operation(case, seed):
    """Return (build(device)->call, host inputs, source/operation description)."""
    import torch
    env = definitions()
    cfg = json.loads((SOURCE/'config.json').read_text())
    t, d, op = case['shapes']['T'],case['shapes']['D'],case['options']['op']
    rng = torch.Generator().manual_seed(seed)
    host, model = {}, None

    def rand(shape, dtype=torch.bfloat16, scale=.1):
        return (torch.randn(shape,generator=rng)*scale).to(dtype)

    note = dict(source='source/model.py',symbol=case['source_symbol'],
                backend='official PyTorch eager composition',
                substitutions=[],includes_allocation=True,
                excludes='input generation, CPU reference, warmup, compilation, device transfers')
    ctx = SimpleNamespace(norm_eps=cfg['norm_eps'],hc_mult=cfg['hc_mult'])
    if op == 'rmsnorm':
        model = env['RMSNorm'](d,cfg['norm_eps'])
        host['x'] = rand((t,d))
    elif op == 'router':
        args = SimpleNamespace(**cfg,gate_temp=1.,norm_topk_prob=True,vision_enabled=True)
        args.get_moe_config = lambda layer_id:(cfg['n_routed_experts'],cfg['n_activated_experts'])
        model = env['Gate'](0,args).to(torch.bfloat16)
        host['x'] = rand((t,d))
        note['substitutions'] = ['linear=F.linear for the explicitly FP32 Gate call; image_mask=None']
    elif op in ('compress_r1','compress_r2'):
        ratio = int(op[-1])
        args = SimpleNamespace(**(cfg|{'max_batch_size':1,'compress_ratios':[ratio]}))
        model = env['Compressor'](args,0)
        host['x'] = rand((1,t,d))
        note['substitutions'] = ['bias-free nn.Linear for explicit BF16/FP32 Compressor weights']
        note['stage'] = 'prefill: start_pos=0, no incomplete compression group'
    elif op == 'mhc_pre':
        host = dict(x=rand((1,t,4,d)),pre=rand((1,t,4),torch.float32))
    elif op == 'mhc_post':
        host = dict(x=rand((1,t,d)),residual=rand((1,t,4,d)),
                    post=rand((1,t,4),torch.float32),comb=rand((1,t,4,4),torch.float32))
    elif op == 'mhc_project':
        host = dict(x=rand((1,t,4,d)),weight=rand((24,4*d),torch.float32))
        note['substitutions'] = ['hc_mixes returns mixes before calling hc_split_sinkhorn; no Sinkhorn cost included']
    elif op == 'swiglu':
        host = dict(gate=rand((t,cfg['moe_inter_dim'])),up=rand((t,cfg['moe_inter_dim'])),
                    weights=torch.rand((t,1),generator=rng),dtype_anchor=torch.empty(0,dtype=torch.bfloat16))
        note['substitutions'] = ['Expert.w1/w3 return precomputed gate/up; w2 is identity; measures clamp/SiLU/multiply/route-weight/cast only']
    elif op == 'o_grouped':
        groups=cfg['o_groups']
        width=cfg['n_heads']*cfg['head_dim']//groups
        host=dict(o=rand((1,t,groups,width)),weight=rand((groups,cfg['o_lora_rank'],width)))
        note['expression'] = "torch.einsum('bsgd,grd->bsgr', o, wo_a)"
        note['substitutions'] = ['isolated wo_a expression from Attention.forward; preceding FP8 QDQ and wo_b excluded']
    elif op in ('index_k','index_weights'):
        k,n = (cfg['head_dim'],cfg['index_head_dim']) if op=='index_k' else (d,cfg['index_n_heads'])
        host=dict(x=rand((t,k)),weight=rand((n,k)))
        note['expression']='F.linear(x, weight)'
        note['substitutions']=['isolated BF16 projection; surrounding QDQ/norm/scale excluded']
    elif op == 'index_score':
        host=dict(q=torch.randint(-2,3,(t,32,128),generator=rng).bfloat16(),
                  k=torch.randint(-2,3,(4096,128),generator=rng).bfloat16(),
                  weights=torch.ones(t,32,dtype=torch.bfloat16))
        note['expression']="(einsum('thd,cd->thc', q, k).relu_()*weights.unsqueeze(-1)).sum(dim=1)"
        note['substitutions']=['flattened B*S query dimension; C=4096 synthetic shared keys; QDQ/projections excluded']
    elif op == 'index_topk':
        host=dict(scores=rand((t,4096),torch.float32))
        note['expression']='scores.topk(512, dim=-1, sorted=False).indices.sort(dim=-1).values'
        note['substitutions']=['precomputed FP32 scores, full decode visibility, offset=0; index output is int32']
    elif op == 'candidate_select':
        host=dict(scores=rand((t,32768),torch.float32))
        note['substitutions']=['precomputed FP32 scores; compress_lens=32768; selects 2048 of 4096 blocks']
    elif op == 'moe_combine':
        # Balanced synthetic top-6 assignment; record actual IDs. Each expert
        # receives each token at most once, as in the official top-k route.
        ids=(torch.arange(t)[:,None]*6+torch.arange(6))%cfg['n_routed_experts']
        host=dict(route_ids=ids,values=rand((t,6,d),torch.float32),shared=rand((t,d)))
        note['expression']='for each expert: y[idx] += expert_output; y += shared_output; cast to BF16'
        note['substitutions']=['precomputed routed and shared expert outputs; route bookkeeping outside timer; balanced synthetic top-6, no all_reduce']
    else:
        raise ValueError('unknown PyTorch operation: '+op)
    if model is not None:
        with torch.no_grad():
            for name,param in model.named_parameters():
                if 'norm' in name or op == 'rmsnorm':
                    param.fill_(1)
                else:
                    param.copy_(rand(tuple(param.shape),param.dtype))
        model.eval().requires_grad_(False)
        host.update({'state.'+k:v.detach().clone() for k,v in model.state_dict().items()})

    def build(device):
        data={k:v.to(device) for k,v in host.items() if not k.startswith('state.')}
        net=copy.deepcopy(model).to(device) if model is not None else None
        if op in ('rmsnorm','router'):
            return lambda:net(data['x'])
        if op.startswith('compress_'):
            return lambda:net(data['x'],0)
        if op == 'mhc_pre':
            return lambda:env['hc_pre'](ctx,data['x'],data['pre'])
        if op == 'mhc_post':
            return lambda:env['hc_post'](ctx,data['x'],data['residual'],data['post'],data['comb'])
        if op == 'mhc_project':
            return lambda:env['hc_mixes'](ctx,data['x'],data['weight'],None,None)
        if op == 'swiglu':
            expert=SimpleNamespace(w1=lambda x:data['gate'],w3=lambda x:data['up'],w2=lambda x:x,
                                   swiglu_limit=cfg['swiglu_limit'])
            return lambda:env['expert_activation'](expert,data['dtype_anchor'],data['weights'])
        if op == 'o_grouped':
            return lambda:torch.einsum('bsgd,grd->bsgr',data['o'],data['weight'])
        if op in ('index_k','index_weights'):
            return lambda:torch.nn.functional.linear(data['x'],data['weight'])
        if op == 'index_score':
            return lambda:(torch.einsum('thd,cd->thc',data['q'],data['k']).relu_()*data['weights'].unsqueeze(-1)).sum(dim=1)
        if op == 'index_topk':
            return lambda:data['scores'].topk(512,dim=-1,sorted=False).indices.sort(dim=-1).values.int()
        if op == 'candidate_select':
            return lambda:env['select_candidate_blocks'](data['scores'],32768,2048,8)
        if op == 'moe_combine':
            groups=[]
            for eid in range(cfg['n_routed_experts']):
                idx,slot=torch.where(host['route_ids']==eid)
                if idx.numel():
                    groups.append((idx.to(device),host['values'][idx,slot].to(device)))
            def combine():
                y=torch.zeros((t,d),dtype=torch.float32,device=device)
                for idx,value in groups:
                    y[idx]+=value
                y+=data['shared']
                return y.bfloat16()
            return combine
        raise AssertionError(op)
    return build,host,note


def check_model_outputs(actual, expected):
    import torch
    actual = list(actual) if isinstance(actual,(list,tuple)) else [actual]
    expected = list(expected) if isinstance(expected,(list,tuple)) else [expected]
    if len(actual)!=len(expected):
        raise ValueError('model output count mismatch')
    checks=[]
    for got,want in zip(actual,expected):
        got,want=got.detach().cpu(),want.detach().cpu()
        # Exact top-k IDs; do not silently excuse changes in routing.
        if not want.is_floating_point():
            torch.testing.assert_close(got,want,rtol=0,atol=0)
            checks.append(dict(dtype=str(want.dtype),exact=True))
        else:
            rtol,atol = ((.02,.005) if want.dtype==torch.bfloat16 else (.001,.0001))
            torch.testing.assert_close(got.float(),want.float(),rtol=rtol,atol=atol,equal_nan=False)
            checks.append(dict(dtype=str(want.dtype),rtol=rtol,atol=atol,
                               max_abs_error=float((got.float()-want.float()).abs().max())))
    return dict(status='passed',reference='same official expression on CPU; not an independent mathematical oracle',outputs=checks)


def input_signature(host):
    """Portable bytes for deterministic profiling/input identity checks."""
    import torch
    return {k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(
        v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()) for k,v in sorted(host.items())}


def run_model_case(args, case):
    import torch
    import tilelang
    from deepseek_v41 import check_source,save,sha,environment_snapshot,measure
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    provenance=check_source()
    save(out/'request.json',dict(case=case,arguments=vars(args)|{'out':str(out)},source=provenance))
    torch.set_num_threads(args.cpu_threads)
    torch.cuda.set_device(0)
    environment_snapshot(out,tilelang)
    with torch.inference_mode():
        build,host,note=make_operation(case,args.seed)
        expected=build('cpu')()
        torch.save(dict(case=case,tensors=host,expected=expected),out/'tensors.pt')
        save(out/'inputs.json',input_signature(host))
        save(out/'model_operation.json',note|{'source_sha256':sha(SOURCE/'model.py'),
                                             'runner_sha256':sha(__file__)})
        call=build('cuda')
        last={}
        def launch():
            last['output']=call()
        def validate():
            return check_model_outputs(last['output'],expected)
        checks=[]
        for _ in range(args.check_repeat):
            launch()
            torch.cuda.synchronize()
            checks.append(validate())
        validation=dict(status='passed',repetitions=checks)
        save(out/'validation.json',validation)
        values=last['output']
        values=[x.detach().cpu() for x in values] if isinstance(values,(list,tuple)) else values.detach().cpu()
        torch.save(values,out/'outputs.pt')
        record=dict(case=case,source=provenance,validation=validation,
                    backend='pytorch_model',simulation_input='not_exported_no_TileLang_TIR',
                    aiu_option_applicable=False,
                    torch=str(torch.__version__),tilelang=str(getattr(tilelang,'__version__','unknown')),
                    device=torch.cuda.get_device_name(0),device_properties=str(torch.cuda.get_device_properties(0)),
                    seed=args.seed,clock_note=args.clock_note,
                    sha256={f:sha(out/f) for f in ('model_operation.json','inputs.json','tensors.pt')})
        save(out/'result.json',record)
        measure(args,launch,validate,out,record,torch)
