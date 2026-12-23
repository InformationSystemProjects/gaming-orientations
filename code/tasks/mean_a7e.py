from mean_pred import *
from gmcmc2026.round3_prediction_improvement import evaluate_candidates
tr,te=[recode(data('2011_temporal_'+n)).panel for n in ['train','test']]
controls=['log_total_num_login_7d','log_total_num_fatigue_exhausted_7d','log_total_num_purchases_7d','male','log_tenure']
for key,a in [('binary',A),('continuous',B)]:
 v,h=evaluate_candidates(tr,te,{'A/C':a,'DD-PCA-2':D},controls)
 v.to_csv(out/('val_'+key+'.csv'),index=False);h.to_csv(out/('a7e_'+key+'.csv'),index=False)
 print(h[h.representation.str.startswith('DD')].to_string(index=False),flush=True)
