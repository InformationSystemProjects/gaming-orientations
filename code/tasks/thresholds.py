from estimate import A, B, read, root
import numpy as np
import pandas as pd
from gmcmc2026.binary_measurement2018 import frozen_cutoffs,binary_columns
results=root/'output/2026'
a=read('cohort2018')
a[['played','purchase_log1p']+A].describe().T.to_csv(results/'later_descriptives.csv')
t=read('forecast');t=t.loc[t.date<='2011-01-27']
basis=read('transfer_basis')
assert t[['characterid','date']].reset_index(drop=True).equals(basis[['characterid','date']])
thresholds,_=frozen_cutoffs(basis[B],(t[B].reset_index(drop=True)>0).astype(int).set_axis(A,axis=1))
frozen=np.asarray(binary_columns(a,thresholds))
print('Frozen shares',frozen.mean(0))
pd.DataFrame({'component':B,'frozen_share':frozen.mean(0),'local_share':a[A].mean().values}).to_csv(results/'transfer_support.csv',index=False)
