import os,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root=Path(__file__).resolve().parent
def job(name):
 a=subprocess.run([sys.executable,str(root/('mean_'+name+'.py'))],capture_output=True,text=True)
 if a.returncode:raise RuntimeError(name+' '+a.stderr[-1600:])
 print(name,'OK',flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:list(pool.map(job,sys.argv[1:] or ['pred','transfer','a7e','lag']))
