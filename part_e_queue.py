import json,os
import pandas as pd
os.makedirs('outputs',exist_ok=True)
t=pd.read_csv('outputs/extraction_results.csv'); t=t[t.status=='accepted'].copy(); tickets=pd.read_csv('data/clean/tickets.csv'); t=t.merge(tickets[['ticket_id','subscriber_id','created_at']],on='ticket_id'); scores=pd.read_csv('outputs/churn_scores.csv'); t=t.merge(scores,on='subscriber_id'); feat=pd.read_csv('outputs/subscriber_features.csv')[['subscriber_id','churned']]; t=t.merge(feat,on='subscriber_id')
urg={'urgent':0,'normal':1,'low':2}; risk={'High':0,'Medium':1,'Low':2}; t['_u']=t.urgency.map(urg); t['_r']=t.risk_band.map(risk)
urgq=t.sort_values(['_u','created_at','ticket_id']).head(25); rq=t.sort_values(['_u','_r','created_at','ticket_id']).head(25)
rq[['ticket_id','subscriber_id','urgency','issue_type','risk_band','churn_probability']].to_csv('outputs/priority_queue.csv',index=False)
base=feat.churned.mean(); def_rate=lambda z: z.drop_duplicates('subscriber_id').churned.mean()
u_rate=def_rate(urgq); r_rate=def_rate(rq); result={'base_churn_rate':float(base),'urgency_only_distinct_subscribers':int(urgq.subscriber_id.nunique()),'urgency_only_churn_rate':float(u_rate),'risk_aware_distinct_subscribers':int(rq.subscriber_id.nunique()),'risk_aware_churn_rate':float(r_rate),'risk_aware_lift':float(r_rate/base),'urgency_only_low_band_tickets':int((urgq.risk_band=='Low').sum())}
json.dump(result,open('outputs/queue_evaluation.json','w'),indent=2)
