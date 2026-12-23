from locations import inputs
from pathlib import Path
import numpy as np,pandas as pd,json
from functools import lru_cache
from dataclasses import fields
from gmcmc2026.specs import ModelSpec
from gmcmc2026.data import DatasetBundle
root=Path(__file__).resolve().parents[1]
opt=json.loads((root/'tasks/design.json').read_text())
cfg=opt['config']
class Registry:
 @staticmethod
 def model_specifications(names):
  return [ModelSpec(**{k:v for k,v in opt['spec'][n].items() if k in {f.name for f in fields(ModelSpec)}}) for n in names]
r=Registry()
def read(n):
 d=pd.read_csv(inputs/(n+'.csv'),dtype={'characterid':'string'},float_precision='round_trip')
 if 'date' in d:d.date=pd.to_datetime(d.date)
 return d
@lru_cache(maxsize=4)
def data(key):
 ids=['characterid','date']
 if key=='2018_frozen_benchmark':
  d=read('cohort2018').drop(columns=['round_team_max','stage_team_max','shop_day_match','pve_group']).merge(read('transfer2018'),on=ids,validate='1:1')
  d['conversion']=(d.purchase_log1p>0).astype(int);p=d[['characterid']].drop_duplicates()
 else:
  p=read('forecast_players')
  d=read('forecast');d=d.loc[(d.date>'2011-01-27')==key.endswith('test')].reset_index(drop=True)
  if key=='2011_frozen_benchmark_train':
   d=d.drop(columns=['DD_PC1','DD_PC2']).merge(read('transfer_basis')[ids+['DD_PC1','DD_PC2']],on=ids,validate='1:1')
  d=d.merge(p,on='characterid',validate='m:1')
 return DatasetBundle(d,p,key,*ids,{})
cfg['data']={'id_col':'characterid','date_col':'date'}
