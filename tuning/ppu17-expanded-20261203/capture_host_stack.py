import os,faulthandler
with open("/home/wch/work/ppu/ppu17-expanded-20261203/host-stack-"+str(os.getpid())+".txt","w") as _stack_out:
    faulthandler.dump_traceback(file=_stack_out)
