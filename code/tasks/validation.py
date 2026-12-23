from locations import inputs
from pathlib import Path
import os
os.environ.setdefault('PYTENSOR_FLAGS','cxx=,mode=FAST_COMPILE,optimizer=fast_compile')
from gmcmc2026 import round3_survey1,round3_survey2
root=Path(__file__).resolve().parents[1]
cfg=dict(project_root=inputs.parent,output_root=root/'output/2026')
if __name__=='__main__':
 round3_survey2.run(cfg)
 round3_survey1.run(cfg)
