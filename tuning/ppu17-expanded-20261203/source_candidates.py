"""Retile the original factories before compilation; keep arithmetic and K order."""
import argparse
import ast
import copy
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine/scripts'))


def changed_source(source,family,mode):
    tree=ast.parse(source)
    f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==family)
    changes=[]
    if family in ('fp8_gemm_kernel','fp4_gemm_kernel'):
        if mode.startswith('bn'):
            target=int(mode[2:])
            for node in ast.walk(f):
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='block_N' for t in node.targets):
                    assert ast.literal_eval(node.value)==128
                    node.value=ast.Constant(target);changes.append('block_N')
            assert changes==['block_N']
        elif mode=='stages4':
            for node in ast.walk(f):
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='Pipelined':
                    for kw in node.keywords:
                        if kw.arg=='num_stages':kw.value=ast.Constant(4);changes.append('pipeline_stages')
            assert changes==['pipeline_stages']
        else:raise ValueError(mode)
    elif family=='sparse_attn_kernel' and mode.startswith('heads'):
        head=int(mode[5:]);assert head in (16,32)
        inner=next(n for n in f.body if isinstance(n,ast.FunctionDef))
        f.body.insert(f.body.index(inner),ast.Assign(targets=[ast.Name(id='head_tile',ctx=ast.Store())],value=ast.Constant(head)))
        class HeadTile(ast.NodeTransformer):
            def visit_Call(self,node):
                if isinstance(node.func,ast.Attribute) and node.func.attr in ('alloc_shared','alloc_fragment','Parallel'):
                    class Extent(ast.NodeTransformer):
                        def visit_Name(self,x):
                            return ast.copy_location(ast.Name(id='head_tile',ctx=x.ctx),x) if x.id=='h' else x
                    node.args=[Extent().visit(a) for a in node.args]
                if isinstance(node.func,ast.Attribute) and node.func.attr=='Kernel':
                    assert len(node.args)==2
                    node.args.append(ast.parse('T.ceildiv(h, head_tile)',mode='eval').body)
                    changes.append('launch_head_axis')
                return self.generic_visit(node)
            def visit_With(self,node):
                self.generic_visit(node)
                for item in node.items:
                    call=item.context_expr
                    if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='Kernel':
                        assert isinstance(item.optional_vars,ast.Tuple) and len(item.optional_vars.elts)==2
                        item.optional_vars.elts.append(ast.Name(id='bz',ctx=ast.Store()))
                return node
            def visit_Subscript(self,node):
                self.generic_visit(node)
                if isinstance(node.value,ast.Name) and node.value.id in ('q','o'):
                    assert isinstance(node.slice,ast.Tuple) and len(node.slice.elts)==4
                    assert isinstance(node.slice.elts[2],ast.Slice)
                    node.slice.elts[2]=ast.Slice(lower=ast.parse('bz * head_tile',mode='eval').body,
                        upper=ast.parse('(bz + 1) * head_tile',mode='eval').body)
                    changes.append(node.value.id+'_head_slice')
                elif isinstance(node.value,ast.Name) and node.value.id=='attn_sink':
                    assert isinstance(node.slice,ast.Name) and node.slice.id=='i'
                    node.slice=ast.parse('bz * head_tile + i',mode='eval').body
                    changes.append('sink_head_slice')
                return node
        HeadTile().visit(inner)
        assert sorted(changes)==sorted(['launch_head_axis','q_head_slice','o_head_slice','sink_head_slice'])
    else:raise ValueError((family,mode))
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)+'\n',changes


def export(name,mode,destination):
    import baseline_tools as core
    from deepseek_v41 import elaborate
    spec=core.read(ROOT/'inputs'/name/'case.json')
    original=(ROOT/'source/kernel.py').read_text(encoding='utf-8')
    source,changes=changed_source(original,spec['family'],mode)
    destination.mkdir(parents=True,exist_ok=True)
    path=destination/'kernel.py';path.write_text(source,encoding='utf-8')
    os.environ['TILELANG_DISABLE_CACHE']='1'
    os.environ['TILELANG_CACHE_DIR']=str(destination/'jit-cache')
    module_spec=importlib.util.spec_from_file_location('candidate_'+name+'_'+mode,path)
    module=importlib.util.module_from_spec(module_spec);sys.modules[module_spec.name]=module
    module_spec.loader.exec_module(module)
    from tilelang import tvm
    from gtsim_tile_export import export as export_bundle
    with tvm.target.Target({'kind':'ppu','arch':'ppu_15'}):
        prim,_=elaborate(module,spec)
        export_bundle(prim,destination/'bundle.json',pass_configs=dict(module.pass_configs),bindings=spec)
    core.save(destination/'source-proof.json',dict(case=spec,mode=mode,changes=changes,
        original_source_sha256=core.sha(ROOT/'source/kernel.py'),candidate_source_sha256=core.sha(path),
        scope='Only tile extent / independent head coordinates / pipeline stage count changed; all original arithmetic and K traversal retained'))
    core.save(destination/'case.json',spec)
    (destination/'tile_inputs.json').write_bytes((ROOT/'inputs'/name/'tile_inputs.json').read_bytes())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case');p.add_argument('mode');p.add_argument('destination',type=Path)
    a=p.parse_args();export(a.case,a.mode,a.destination)
