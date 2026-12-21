import pandas as pd,numpy as np
from scipy.stats import t
from pathlib import Path
G=Path('generated/decision')
p=pd.read_csv(G/'decision_plans.csv')
tests=pd.read_csv(G/'decision_value_tests.csv')
def holm(s):
    a=s.dropna().sort_values()
    return (a*np.arange(len(a),0,-1)).cummax().clip(upper=1)
tests['holm_all_estimable']=holm(tests.dm_p_two_sided)
tests['holm_nominal_estimable']=holm(tests.loc[tests.uncertainty_set=='nominal','dm_p_two_sided'])
tests.to_csv('verification/forecast_multiplicity.csv',index=False)
print(tests.dm_p_two_sided.count(),tests.holm_nominal_estimable.count(),tests.holm_nominal_estimable.min(),tests.holm_all_estimable.min())
print(tests.loc[tests.dm_p_two_sided<.05,['uncertainty_set','gamma','mean_difference','dm_p_two_sided','realised_total_difference_pct']])
q=p.query('uncertainty_set=="nominal" and budget_ratio==1 and plan=="free" and objective=="gross_margin"')
u=q.pivot(index=['district','year_end'],columns='yield_source',values='loss')
d=u.EN_cutoff2-u.Climatology_cutoff2
z=d.groupby(level=0).mean()
def pval(x):
    return 2*t.sf(abs(x.mean()/x.sem()),len(x)-1)
r=tests.query('uncertainty_set=="nominal" and budget_ratio==1 and plan=="free" and objective=="gross_margin" and EN_vs=="Climatology_cutoff2"').iloc[0]
assert len(z)==16 and len(d)==48 and abs(pval(z)-r.dm_p_two_sided)<1e-9 and abs(d.mean()-r.mean_difference)<1e-7
data=[]
for i in z.index:
    h=z.drop(i)
    data.append([i,h.mean(),pval(h)])
df=pd.DataFrame(data,columns=['excluded_district','EN_minus_climatology_Tk_ha','unadjusted_p'])
df.to_csv('verification/leave_one_district_out.csv',index=False)
print('Leave-one-district sensitivity',df.iloc[:,1:].agg(['min','max']),sum(df.unadjusted_p<.05))
print('year means',d.groupby(level=1).mean())
print('Nominal max mean regret',p.query('uncertainty_set=="nominal"').groupby(['objective','plan','budget_ratio','yield_source']).loss.mean().groupby(level=0).max())
print('Nominal least-fallow at 0.80',p.query('uncertainty_set=="nominal" and plan=="least" and budget_ratio==0.8').groupby('objective').plan_differs_from_EN.sum())
