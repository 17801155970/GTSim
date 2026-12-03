"""No card required: scenario/index contracts and CPU execution of model ops."""
import importlib.util
import json
from pathlib import Path
import unittest
from model_cases import important_cases,attention_indices


class ImportantPlan(unittest.TestCase):
    def test_expected_coverage_and_unique_names(self):
        cases=important_cases()
        self.assertEqual(len(cases),85)
        self.assertEqual(len({c['name'] for c in cases}),len(cases))
        self.assertEqual({c['group'] for c in cases},{'gemm','attention','quant','mhc','norm','moe','compress','index'})
        by_name={c['name']:c for c in cases}
        self.assertEqual(by_name['expert_down_t256']['shapes'],dict(M=256,N=5120,K=2304))
        self.assertEqual(by_name['q_b_t32']['shapes'],dict(M=32,N=32768,K=1280))
        self.assertEqual(by_name['qdq_latent_fp4_t32']['shapes']['N'],512)
        self.assertEqual(by_name['qdq_o_fp8_t32']['shapes']['M'],256)

    def test_attention_indices_are_causal_and_in_bounds(self):
        for c in important_cases():
            if c['family']!='sparse_attn_kernel':
                continue
            s,o=c['shapes'],c['options']
            indices=attention_indices(c)
            self.assertEqual(len(indices),s['b'])
            for batch in indices:
                self.assertEqual(len(batch),s['m'])
                for qi,row in enumerate(batch):
                    self.assertEqual(len(row),s['topk'])
                    self.assertTrue(all(-1<=i<s['n'] for i in row))
                    self.assertEqual(len([i for i in row if i>=0]),len(set(i for i in row if i>=0)))
                    if o['stage']=='prefill':
                        self.assertTrue(all(i<=qi for i in row[:o['window_slots']] if i>=0))
                        if o['ratio']:
                            self.assertTrue(all((i-o['window_storage']+1)*o['ratio']<=qi+1
                                                for i in row[o['window_slots']:] if i>=0))

    def test_per_case_manifests_match_plan(self):
        base=Path(__file__).parent
        for c in important_cases():
            category={'tilelang':'tilelang','pytorch_model':'pytorch'}[c['backend']]
            folder=base/category/c['name']
            manifest=json.loads((folder/'case.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['spec'],c)
            self.assertTrue((folder/'run.py').is_file())
            for item in manifest['source_files']:
                self.assertTrue((folder/item).is_file())


@unittest.skipUnless(importlib.util.find_spec('torch'),'requires CPU PyTorch')
class ModelCPU(unittest.TestCase):
    def test_all_native_operations_run_repeatably(self):
        import torch
        from model_ops import make_operation,check_model_outputs,input_signature
        torch.set_num_threads(2)
        with torch.inference_mode():
            for case in important_cases():
                if case.get('backend')!='pytorch_model' or case['shapes']['T']!=32:
                    continue
                with self.subTest(case=case['name']):
                    build,host,note=make_operation(case,7)
                    a,b=build('cpu')(),build('cpu')()
                    self.assertEqual(check_model_outputs(a,b)['status'],'passed')
                    self.assertEqual(input_signature(host),input_signature(make_operation(case,7)[1]))
                    self.assertTrue(note['symbol'])

    def test_native_numerical_formulas(self):
        import torch
        from model_ops import make_operation
        torch.set_num_threads(2)
        cases={c['name']:c for c in important_cases()}
        with torch.inference_mode():
            for op in ('mhc_pre','mhc_post','mhc_project','swiglu'):
                build,x,_=make_operation(cases[op+'_t32'],7)
                actual=build('cpu')()
                if op=='mhc_pre':
                    ref=sum(x['x'][:,:,i,:].float()*x['pre'][:,:,i,None] for i in range(4)).bfloat16()
                elif op=='mhc_post':
                    ref=(torch.einsum('bsij,bsid->bsjd',x['comb'],x['residual'].float())+
                         x['post'][...,None]*x['x'][:,:,None,:]).bfloat16()
                elif op=='mhc_project':
                    flat=x['x'].flatten(2).float()
                    ref=(flat@x['weight'].T)/torch.sqrt(flat.square().mean(-1,keepdim=True)+1e-20)
                else:
                    gate=x['gate'].float().clamp(max=10)
                    ref=(gate*torch.sigmoid(gate)*x['up'].float().clamp(-10,10)*x['weights']).bfloat16()
                torch.testing.assert_close(actual,ref,rtol=.02,atol=.005)


if __name__=='__main__':
    unittest.main()
