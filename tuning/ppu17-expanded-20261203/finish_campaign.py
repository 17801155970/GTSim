"""Finish only after every scheduled candidate and recheck has a receipt."""
import json, pathlib, subprocess, sys, time
P=pathlib.Path(__file__).resolve().parent
last=None
while True:
    status=(len(list((P/'runs').glob('*/result.json'))),len(list((P/'source-runs').glob('*/result.json'))),(P/'combination-complete.json').exists())
    if status!=last: print(status,flush=True);last=status
    if status==(49,31,True):break
    time.sleep(30)
# Let queue coordinators finish their summary writes before sealing.
time.sleep(20)
subprocess.run([sys.executable,str(P/'run_sources.py'),'--workers','3','--resume'],cwd=P,check=True)
subprocess.run([sys.executable,str(P/'finalize.py')],cwd=P,check=True)
subprocess.run(['tar','--exclude=*.tar.gz','--exclude=*.png','--exclude=__pycache__','--exclude=jit-cache','-czf',str(P/'complete-artifacts.tar.gz'),'-C',str(P),'.'],check=True)
print('READY complete-artifacts.tar.gz',flush=True)
