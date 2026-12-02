"""Read-only SAIL/PPU preflight; does not install packages or change clocks."""
import json
import sys
from deepseek_v41 import check_source,load_kernel


def main():
    check_source()
    try:
        import torch
        import tilelang
        from tilelang import tvm
        target=tvm.target.Target({'kind':'ppu','arch':'ppu_15'})
        for dtype in ('float8_e4m3fn','float8_e8m0fnu'):
            if not hasattr(torch,dtype):
                raise RuntimeError('PPU PyTorch lacks '+dtype)
        if not torch.cuda.is_available():
            raise RuntimeError('PPU CUDA-compatible runtime/device is not available')
        module=load_kernel()
        result=dict(python=sys.executable,torch=str(torch.__version__),tilelang=str(getattr(tilelang,'__version__','unknown')),
                    tilelang_file=str(tilelang.__file__),target=str(target),device=torch.cuda.get_device_name(0),
                    capability=list(torch.cuda.get_device_capability(0)),
                    expected_capability_note='site reports (8,9); capability alone does not identify backend',
                    upstream_pass_configs={str(k):v for k,v in module.pass_configs.items()})
        print(json.dumps(result,indent=2))
    except Exception as error:
        raise SystemExit('Preflight failed: '+str(error)+'\nUse the site-provided SAIL SDK container/Python; do not install upstream CUDA TileLang as a substitute.')


if __name__=='__main__':
    main()
