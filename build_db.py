import sqlite3,os,pandas as pd
os.makedirs('outputs',exist_ok=True)
if os.path.exists('data/care.db'): os.remove('data/care.db')
con=sqlite3.connect('data/care.db'); con.execute('PRAGMA foreign_keys=ON'); con.executescript(open('schema.sql').read())
def load_csv(table,path):
 d=pd.read_csv(path,keep_default_na=False)
 if table=='subscribers':
  d=d[['subscriber_id','name','phone','city','plan_id','contract','tenure_months','monthly_charges_inr','support_calls_30d','autopay','signup_date','cancellation_reason','retention_offer_declined','churned']].copy(); d['autopay']=d.autopay.map({'Yes':1,'No':0})
 d.to_sql(table,con,if_exists='append',index=False)
for t,p in [('plans','data/plans.csv'),('subscribers','data/clean/subscribers.csv'),('agents','data/agents.csv'),('tickets','data/clean/tickets.csv'),('monthly_usage','data/clean/monthly_usage.csv')]: load_csv(t,p)
counts=[]
for t in ['plans','subscribers','agents','tickets','monthly_usage']: counts.append([t,con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]])
pd.DataFrame(counts,columns=['table','rows']).to_csv('outputs/db_counts.csv',index=False)
# Constraint checks isolated with savepoints
s=pd.read_sql_query('SELECT * FROM subscribers LIMIT 1',con).iloc[0].to_dict(); phone=s['phone']
def attempt(name,sql,args=()):
 con.execute('SAVEPOINT testx'); raised=False; msg=''
 try: con.execute(sql,args)
 except sqlite3.IntegrityError as e: raised=True; msg=str(e)
 finally: con.execute('ROLLBACK TO testx'); con.execute('RELEASE testx')
 return [name,raised,msg]
results=[]
results.append(attempt('fk_unknown_plan',"INSERT INTO subscribers(subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,autopay,retention_offer_declined,churned) VALUES('SX','x','9999999999','x','P99','month-to-month',1,1,0,0,0)"))
results.append(attempt('pk_duplicate',"INSERT INTO subscribers(subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,autopay,retention_offer_declined,churned) VALUES('S0001','x','8888888888','x','P01','month-to-month',1,1,0,0,0)"))
results.append(attempt('unique_phone',"INSERT INTO subscribers(subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,autopay,retention_offer_declined,churned) VALUES('SX','x',?,'x','P01','month-to-month',1,1,0,0,0)",(phone,)))
results.append(attempt('not_null_name',"INSERT INTO subscribers(subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,autopay,retention_offer_declined,churned) VALUES('SX',NULL,'8888888888','x','P01','month-to-month',1,1,0,0,0)"))
results.append(attempt('fk_unknown_subscriber',"INSERT INTO tickets(ticket_id,subscriber_id,created_at,category,channel,priority,city,agent_id,text) VALUES('TX','S9999','2026-10-01','billing','app','Low','Delhi','A01','x')"))
con.execute('SAVEPOINT testx'); con.execute("INSERT INTO subscribers(subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,autopay,retention_offer_declined,churned) VALUES('SX','x','8888888888','x','P01','month-to-month',1,1,0,0,0)"); v=con.execute("SELECT country,support_calls_30d FROM subscribers WHERE subscriber_id='SX'").fetchone(); con.execute('ROLLBACK TO testx'); con.execute('RELEASE testx'); results.append(['defaults',False,f'country={v[0]};support_calls_30d={v[1]}'])
pd.DataFrame(results,columns=['test','raised','message']).to_csv('outputs/constraint_tests.csv',index=False)
con.close()
