import os, re, json, hashlib, random
import pandas as pd, numpy as np
from part_a_ingest import fetch_all
from mock_api import MockTicketAPI
from schema_check import SCHEMA,validate_record
MISSING={'','na','null','none'}

def clean_subscribers(write=True):
    raw=pd.read_csv('data/raw_subscribers.csv',dtype=str,keep_default_na=False); plans=pd.read_csv('data/plans.csv')
    audit=[]
    def miss(s): return s.astype(str).str.strip().str.lower().isin(MISSING)
    exact=int(raw.duplicated().sum()); after=raw.drop_duplicates(); keydup=int(after.duplicated('subscriber_id').sum())
    checks={'rows':len(raw),'exact_duplicate_rows':exact,'key_duplicate_rows_after_exact':keydup,
    'missing_tenure_months':int(miss(raw.tenure_months).sum()),'missing_monthly_charges_inr':int(miss(raw.monthly_charges_inr).sum()),'missing_support_calls_30d':int(miss(raw.support_calls_30d).sum()),'missing_plan_id':int(miss(raw.plan_id).sum()),'contract_distinct_raw':raw.contract.nunique(),'city_distinct_raw':raw.city.nunique(),
    'tenure_out_of_range':int((~pd.to_numeric(raw.tenure_months,errors='coerce').between(1,72)).sum()),'monthly_charges_not_positive':int((pd.to_numeric(raw.monthly_charges_inr,errors='coerce')<=0).sum()),'billing_total_mismatch':int((pd.to_numeric(raw.total_billed_inr,errors='coerce') != pd.to_numeric(raw.tenure_months,errors='coerce')*pd.to_numeric(raw.monthly_charges_inr,errors='coerce')).sum()),'unparseable_signup_date':int(pd.to_datetime(raw.signup_date,errors='coerce').isna().sum()),'unknown_plan_id':int((~raw.plan_id.isin(plans.plan_id.astype(str)) & ~miss(raw.plan_id)).sum())}
    pd.DataFrame([{'check':k,'value':v} for k,v in checks.items()]).to_csv('outputs/audit_report.csv',index=False)
    rawv=[]
    for _,r in raw.iterrows(): rawv.extend(validate_record(r.to_dict()))
    # normalize
    d=raw.copy()
    for c in d.columns:
        d[c]=d[c].astype(str).str.strip().str.replace(r'\s+',' ',regex=True)
        if c!='cancellation_reason': d.loc[d[c].str.lower().isin(MISSING),c]=''
    d['name']=d.name.str.title(); d['phone']=d.phone.str.replace(r'\D','',regex=True).str[-10:]
    d['contract']=d.contract.str.lower().str.replace(' ','-',regex=False).replace({'mnth-to-month':'month-to-month'})
    d['city']=d.city.str.title()
    d=d.drop_duplicates()
    d['_order']=np.arange(len(d)); d=d.sort_values(['last_updated','_order']).drop_duplicates('subscriber_id',keep='last').sort_values('_order')
    validplans=set(plans.plan_id.astype(str)); rejected=[]
    for _,r in d[d.plan_id.eq('')].iterrows(): rejected.append(['subscriber',r.subscriber_id,'missing_plan_id'])
    for _,r in d[(~d.plan_id.isin(validplans)) & d.plan_id.ne('')].iterrows(): rejected.append(['subscriber',r.subscriber_id,'unknown_plan_id'])
    d=d[d.plan_id.isin(validplans)].copy()
    for c in ['tenure_months','monthly_charges_inr','support_calls_30d','total_billed_inr','retention_offer_declined','churned']:
        d[c]=pd.to_numeric(d[c],errors='coerce')
    d.loc[~d.tenure_months.between(1,72),'tenure_months']=np.nan; d.loc[d.monthly_charges_inr<=0,'monthly_charges_inr']=np.nan
    flags={c:d[c].isna() for c in ['tenure_months','monthly_charges_inr','support_calls_30d']}
    for c in ['tenure_months','support_calls_30d']: d[c]=d[c].fillna(d[c].median())
    d['monthly_charges_inr']=d.groupby('plan_id').monthly_charges_inr.transform(lambda s:s.fillna(s.median()))
    for c in flags: d[c+'_imputed']=flags[c]
    dt=pd.to_datetime(d.signup_date,errors='coerce'); d['signup_date_invalid']=dt.isna(); d['signup_date']=dt.dt.strftime('%Y-%m-%d').fillna('')
    d['billing_mismatch']=(d.total_billed_inr != d.tenure_months*d.monthly_charges_inr) & ~d.tenure_months_imputed & ~d.monthly_charges_inr_imputed
    cols=['subscriber_id','name','phone','city','plan_id','contract','tenure_months','monthly_charges_inr','support_calls_30d','autopay','signup_date','cancellation_reason','retention_offer_declined','churned','tenure_months_imputed','monthly_charges_inr_imputed','support_calls_30d_imputed','billing_mismatch','signup_date_invalid']
    d=d.sort_values('subscriber_id').reset_index(drop=True)
    for c in ['tenure_months','support_calls_30d','retention_offer_declined','churned']: d[c]=d[c].astype(int)
    d[cols].to_csv('data/clean/subscribers.csv',index=False)
    cleanv=[]
    for _,r in d.iterrows(): cleanv.extend(validate_record(r.to_dict()))
    rows=[]
    for stage,errs in [('raw',rawv),('clean',cleanv)]:
        from collections import Counter
        for (f,rule),n in Counter(errs).items(): rows.append([stage,f,rule,n])
        rows.append([stage,'ALL','rows_with_any_violation',len(set(i for i,rec in enumerate(raw.to_dict('records') if stage=='raw' else d.to_dict('records')) if validate_record(rec)) )])
    pd.DataFrame(rows,columns=['stage','field','rule','violations']).to_csv('outputs/validation_report.csv',index=False)
    return d,raw,checks,rejected,exact,keydup

def main():
    os.makedirs('outputs',exist_ok=True); os.makedirs('data/clean',exist_ok=True)
    d,raw,checks,rejected,exact,keydup=clean_subscribers()
    hash_run1=hashlib.sha256(open('data/clean/subscribers.csv','rb').read()).hexdigest()
    d,raw,checks,rejected,exact,keydup=clean_subscribers()
    hash_run2=hashlib.sha256(open('data/clean/subscribers.csv','rb').read()).hexdigest()
    tickets=fetch_all(MockTicketAPI(),sleep=lambda s:None)
    rows,st=tickets; seen=set(); rows=[r for r in rows if not (r['ticket_id'] in seen or seen.add(r['ticket_id']))]
    if not os.path.exists('outputs/ingest_report.json'): import part_a_ingest; part_a_ingest.main()
    valid=set(d.subscriber_id); keep=[]
    for r in rows:
        if r['subscriber_id'] not in valid: rejected.append(['ticket',r['ticket_id'],'orphan_subscriber']); continue
        keep.append(r)
    t=pd.DataFrame(keep); t['created_at']=pd.to_datetime(t.created_at).dt.strftime('%Y-%m-%dT%H:%M:%S'); t['resolution_hours']=t.resolution_hours.map(lambda x:'' if x is None else x)
    t=t[['ticket_id','subscriber_id','created_at','category','channel','priority','city','agent_id','resolution_hours','text']].sort_values('ticket_id'); t.to_csv('data/clean/tickets.csv',index=False)
    u=pd.read_csv('data/monthly_usage.csv'); bad=u[~u.subscriber_id.isin(valid)]
    rejected += [['monthly_usage',f'{r.subscriber_id}|{r.month}','orphan_subscriber'] for r in bad.itertuples()]
    u=u[u.subscriber_id.isin(valid)]; u.to_csv('data/clean/monthly_usage.csv',index=False)
    pd.DataFrame(rejected,columns=['entity','record_id','reason']).to_csv('outputs/rejected_rows.csv',index=False)
    # Experiment on valid non-missing original charges
    orig=raw.copy(); orig['_ord']=np.arange(len(orig)); orig=orig.sort_values(['last_updated','_ord']).drop_duplicates('subscriber_id',keep='last'); orig['charge']=pd.to_numeric(orig.monthly_charges_inr,errors='coerce'); orig=orig[orig.charge>0].sort_values('subscriber_id')
    # Evaluate against cleaned observed charges, but only where the selected raw record was valid.
    truth=d[['subscriber_id','monthly_charges_inr','plan_id']].merge(orig[['subscriber_id','charge']],on='subscriber_id'); truth=truth.sort_values('subscriber_id'); truth['charge']=truth.monthly_charges_inr; ids=list(truth.subscriber_id); n=len(ids); chosen=random.Random(7).sample(range(n),200); exp=truth.iloc[chosen].copy(); train=truth.drop(index=truth.index[chosen])
    vals=[]
    for name,pred in [('global_mean',train.charge.mean()),('global_median',train.charge.median())]: vals.append([name,float(np.mean(np.abs(exp.charge-pred)))])
    mp=train.groupby('plan_id').charge.median(); p=exp.apply(lambda r:mp[r.plan_id],axis=1); vals.append(['plan_median',float(np.mean(np.abs(exp.charge-p)))])
    pd.DataFrame(vals,columns=['strategy','mae_inr']).to_csv('outputs/imputation_experiment.csv',index=False)
    # repeatability hashes from deterministic written file
    h=hash_run1
    json.dump({'exact_duplicates_dropped':exact,'stale_key_duplicates_dropped':keydup,'rejected_subscribers':len([x for x in rejected if x[0]=='subscriber']),'imputed_tenure_months':int(d.tenure_months_imputed.sum()),'imputed_monthly_charges_inr':int(d.monthly_charges_inr_imputed.sum()),'imputed_support_calls_30d':int(d.support_calls_30d_imputed.sum()),'billing_mismatch_flagged':int(d.billing_mismatch.sum()),'signup_date_invalid_flagged':int(d.signup_date_invalid.sum()),'subscribers_out':len(d),'tickets_out':len(t),'usage_rows_out':len(u),'rejected_tickets':len([x for x in rejected if x[0]=='ticket']),'rejected_usage_rows':len(bad),'sha256_run1':hash_run1,'sha256_run2':hash_run2},open('outputs/clean_log.json','w'),indent=2)
if __name__=='__main__': main()
