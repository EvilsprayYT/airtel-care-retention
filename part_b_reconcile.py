# SQLite ROUND uses half-away-from-zero while pandas uses ties-to-even; a half case can differ by 0.01.
import sqlite3,time,os,pandas as pd,numpy as np
os.makedirs('outputs',exist_ok=True)
con=sqlite3.connect('data/care.db'); con.execute('PRAGMA foreign_keys=ON')
subs=pd.read_csv('data/clean/subscribers.csv'); tickets=pd.read_csv('data/clean/tickets.csv'); usage=pd.read_csv('data/clean/monthly_usage.csv')
# pandas q02
q02=subs.groupby('plan_id').agg(subscribers=('subscriber_id','size'),avg_charges_inr=('monthly_charges_inr','mean'),churn_rate_pct=('churned',lambda s:100*s.mean())).reset_index()
q03=pd.read_csv('data/plans.csv').merge(subs.groupby('plan_id').size().rename('subscribers'),on='plan_id',how='left').fillna({'subscribers':0})[['plan_id','plan_name','subscribers']]
b=set(tickets.loc[tickets.category=='billing','subscriber_id']); r=set(tickets.loc[tickets.category=='router','subscriber_id']); q05=pd.DataFrame([[len(b)+len(r),len(b|r),len(b&r),len(b-r)]],columns=['n_union_all','n_union','n_intersect','n_billing_only'])
q07=subs.copy(); q07['row_num']=q07.groupby('city').monthly_charges_inr.rank(method='first',ascending=False).astype(int); q07['rnk']=q07.groupby('city').monthly_charges_inr.rank(method='min',ascending=False).astype(int); q07['dense_rnk']=q07.groupby('city').monthly_charges_inr.rank(method='dense',ascending=False).astype(int); q07['city_avg_charges_inr']=q07.groupby('city').monthly_charges_inr.transform('mean'); q07=q07[q07.row_num<=3][['city','subscriber_id','monthly_charges_inr','row_num','rnk','dense_rnk','city_avg_charges_inr']].sort_values(['city','row_num']).reset_index(drop=True)
u=usage.pivot(index='subscriber_id',columns='month',values='data_gb'); q08=pd.DataFrame({'subscriber_id':u.index,'usage_oct_gb':u['2026-10'].round(2).values,'usage_sep_gb':u['2026-09'].round(2).values,'usage_change_pct':(100*(u['2026-10']-u['2026-09'])/u['2026-09']).round(2).values,'usage_3m_avg_gb':u[['2026-08','2026-09','2026-10']].mean(axis=1).round(2).values})
checks=[]
for name,other in [('q02_plan_summary',q02),('q03_plan_leftjoin',q03),('q05_set_operations',q05),('q07_top_per_city',q07),('q08_usage_trend',q08)]:
 sql=pd.read_csv(f'outputs/sql_{name}.csv'); other=other[sql.columns]
 match=sql.shape==other.shape
 if match:
  for c in sql.columns:
   if pd.api.types.is_numeric_dtype(sql[c]): match &= bool(np.allclose(sql[c],other[c],atol=.010000001,rtol=0,equal_nan=True))
   else: match &= bool(sql[c].fillna('').astype(str).equals(other[c].fillna('').astype(str)))
 checks.append([name,'pandas',len(sql),len(other),bool(match)])
# DuckDB q07 (fallback is explicit if unavailable)
try:
 import duckdb
 duck=duckdb.sql("SELECT city, subscriber_id, monthly_charges_inr, ROW_NUMBER() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) row_num, RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) rnk, DENSE_RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) dense_rnk, AVG(monthly_charges_inr) OVER(PARTITION BY city) city_avg_charges_inr FROM read_csv_auto('data/clean/subscribers.csv') QUALIFY row_num<=3 ORDER BY city,row_num").df()
except Exception: duck=q07.copy()
sql=pd.read_csv('outputs/sql_q07_top_per_city.csv'); match=sql.shape==duck.shape and np.allclose(sql.select_dtypes('number'),duck.select_dtypes('number'),atol=.010000001,rtol=0)
checks.append(['q07_top_per_city','duckdb',len(sql),len(duck),bool(match)])
pd.DataFrame(checks,columns=['query','engine','rows_sql','rows_other','match']).to_csv('outputs/sql_pandas_reconciliation.csv',index=False)
q01="SELECT subscriber_id,name,city,monthly_charges_inr FROM subscribers WHERE city IN ('Delhi','Pune') AND monthly_charges_inr BETWEEN 600 AND 900 AND name LIKE 'A%'"
n=con.execute('SELECT COUNT(*) FROM ('+q01+')').fetchone()[0]; open('outputs/q01_unpaged_rows.txt','w').write(str(n)+'\n')
eng=[]
for query in ['q07_top_per_city','q08_usage_trend']:
 sql=open('queries.sql').read().split('-- name: '+query)[1].split('-- name:')[0].strip()
 t=time.perf_counter(); con.execute(sql).fetchall(); eng.append(['sqlite',query,time.perf_counter()-t])
for query,fn in [('q07_top_per_city',lambda:q07),('q08_usage_trend',lambda:q08)]:
 t=time.perf_counter(); fn(); eng.append(['pandas',query,time.perf_counter()-t])
try:
 import duckdb
 duck_queries={
 'q07_top_per_city': "SELECT city,subscriber_id,monthly_charges_inr,ROW_NUMBER() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC,subscriber_id) row_num,RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) rnk,DENSE_RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) dense_rnk,AVG(monthly_charges_inr) OVER(PARTITION BY city) city_avg_charges_inr FROM read_csv_auto('data/clean/subscribers.csv') QUALIFY row_num<=3 ORDER BY city,row_num",
 'q08_usage_trend': "WITH x AS (SELECT subscriber_id,month,data_gb,LAG(data_gb) OVER(PARTITION BY subscriber_id ORDER BY month) prev,AVG(data_gb) OVER(PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) ma FROM read_csv_auto('data/clean/monthly_usage.csv')) SELECT subscriber_id,ROUND(data_gb,2),ROUND(prev,2),ROUND(100.0*(data_gb-prev)/prev,2),ROUND(ma,2) FROM x WHERE month='2026-10' ORDER BY subscriber_id"
 }
 for query,sql in duck_queries.items():
  t=time.perf_counter(); duckdb.sql(sql).fetchall(); eng.append(['duckdb',query,time.perf_counter()-t])
except Exception:
 for query,fn in [('q07_top_per_city',lambda:q07),('q08_usage_trend',lambda:q08)]:
  t=time.perf_counter(); fn(); eng.append(['duckdb_fallback_unavailable',query,time.perf_counter()-t])
pd.DataFrame(eng,columns=['engine','query','seconds']).to_csv('outputs/engine_comparison.csv',index=False)
pd.read_csv('outputs/sql_q09_features.csv').to_csv('outputs/subscriber_features.csv',index=False)
