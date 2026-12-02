import os,json
import numpy as np,pandas as pd
from scipy import stats
os.makedirs('outputs',exist_ok=True)
t=pd.read_csv('data/clean/tickets.csv'); closed=t[t.resolution_hours.notna() & (t.resolution_hours.astype(str)!='')].copy(); closed['resolution_hours']=pd.to_numeric(closed.resolution_hours); x=closed.resolution_hours; n=len(x); mu=x.mean(); sd=x.std(ddof=0); q1=x.quantile(.25); q3=x.quantile(.75); iqr=q3-q1
pd.DataFrame([['n',n],['mean',mu],['median',x.median()],['std_sample',x.std(ddof=1)],['std_population',sd],['skew',x.skew()],['q1',q1],['q3',q3]],columns=['metric','value']).to_csv('outputs/descriptives.csv',index=False)
pd.DataFrame([['IQR',1,int((x>q3+iqr).sum())],['IQR',1.5,int((x>q3+1.5*iqr).sum())],['IQR',3,int((x>q3+3*iqr).sum())],['z_score',3,int((np.abs((x-x.mean())/sd)>3).sum())]],columns=['method','parameter','count']).to_csv('outputs/outliers.csv',index=False)
popcity=closed.city.value_counts(normalize=True); rows=[]
for method,sample in [('srs',closed.sample(400,random_state=7)),('stratified',closed.groupby('city',group_keys=False).sample(frac=400/len(closed),random_state=7)),('convenience',closed.sort_values(['city','ticket_id']).head(400))]:
 sh=sample.city.value_counts(normalize=True); tvd=.5*sum(abs(sh.get(c,0)-popcity.get(c,0)) for c in set(sh.index)|set(popcity.index)); rows.append([method,len(sample),abs(sample.resolution_hours.mean()-mu),tvd])
pd.DataFrame(rows,columns=['method','n','mean_error','city_tvd']).to_csv('outputs/sampling.csv',index=False)
rng=np.random.default_rng(42); vals=x.to_numpy(); means=np.array([rng.choice(vals,size=50,replace=True).mean() for _ in range(500)])
json.dump({'empirical_sd_of_means':means.std(ddof=1),'theoretical_se':sd/np.sqrt(50),'ratio':means.std(ddof=1)/(sd/np.sqrt(50)),'skew_of_means':stats.skew(means),'skew_of_population':stats.skew(vals)},open('outputs/clt.json','w'),indent=2)
# tests
weekday=closed[pd.to_datetime(closed.created_at).dt.dayofweek<5].resolution_hours.to_numpy(); weekend=closed[pd.to_datetime(closed.created_at).dt.dayofweek>=5].resolution_hours.to_numpy()
t1=(x.mean()-24)/(x.std(ddof=1)/np.sqrt(n)); p1=2*stats.t.sf(abs(t1),n-1)
t2=(weekday.mean()-weekend.mean())/np.sqrt(weekday.var(ddof=1)/len(weekday)+weekend.var(ddof=1)/len(weekend)); p2=2*stats.t.sf(abs(t2),len(weekday)+len(weekend)-2)
ag=pd.read_csv('data/agents.csv'); diff=ag.hours_before-ag.hours_after; t3=diff.mean()/(diff.std(ddof=1)/np.sqrt(len(diff))); p3=2*stats.t.sf(abs(t3),len(diff)-1)
cities=['Bengaluru','Delhi','Hyderabad','Mumbai']; groups=[closed.loc[closed.city==c,'resolution_hours'].to_numpy() for c in cities]; f4,p4=stats.f_oneway(*groups); tab=pd.crosstab(closed.loc[closed.city.isin(cities),'city'],closed.loc[closed.city.isin(cities),'channel']); chi,p5,df5,_=stats.chi2_contingency(tab)
tests=[['T1','One-sample mean versus 24 hours',t1,n-1,p1,'reject_H0' if p1<.05 else 'fail_to_reject_H0'],['T2','Weekday versus weekend mean',t2,len(weekday)+len(weekend)-2,p2,'reject_H0' if p2<.05 else 'fail_to_reject_H0'],['T3','Paired agent hours before versus after',t3,len(diff)-1,p3,'reject_H0' if p3<.05 else 'fail_to_reject_H0'],['T4','ANOVA across four metro cities',f4,3,p4,'reject_H0' if p4<.05 else 'fail_to_reject_H0'],['T5','City versus channel independence',chi,df5,p5,'reject_H0' if p5<.05 else 'fail_to_reject_H0']]
pd.DataFrame(tests,columns=['test_id','description','statistic','df','p_value','decision']).to_csv('outputs/hypothesis_tests.csv',index=False)
ci=[]
for c in cities:
 v=closed.loc[closed.city==c,'resolution_hours']; m=v.mean(); half=stats.t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)); ci.append([c,len(v),m,m-half,m+half])
pd.DataFrame(ci,columns=['city','n','mean','ci_low','ci_high']).to_csv('outputs/confidence_intervals.csv',index=False)
errs=[]; base=vals-vals.mean()
for true_mean,size in [(24,40),(28,40),(24,160),(28,160)]:
 rng=np.random.default_rng(11); rej=0; pop=base+true_mean; crit=stats.t.ppf(.975,size-1)
 for _ in range(2000):
  a=rng.choice(pop,size=size,replace=True); stat=(a.mean()-24)/(a.std(ddof=1)/np.sqrt(size)); rej+=abs(stat)>crit
 errs.append([true_mean,size,rej/2000])
pd.DataFrame(errs,columns=['true_mean','sample_size','rejection_rate']).to_csv('outputs/error_rates.csv',index=False)
