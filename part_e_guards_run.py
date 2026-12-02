import pandas as pd
from guards import guard,RateLimiter
g=pd.read_csv('data/guard_tests.csv',keep_default_na=False); pd.DataFrame([[r.test_id,r.expected,guard(r.text),guard(r.text)==r.expected] for r in g.itertuples()],columns=['test_id','expected','got','pass']).to_csv('outputs/guard_results.csv',index=False)
lim=RateLimiter(10,60); ts=[0,1,2,3,4,5,6,7,8,9,10,11,59,60,61,70]; pd.DataFrame([[i,t,lim.allow(t)] for i,t in enumerate(ts)],columns=['index','timestamp','allowed']).to_csv('outputs/rate_limit_results.csv',index=False)
