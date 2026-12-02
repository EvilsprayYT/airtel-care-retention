import os, time
import requests
from mock_api import MockTicketAPI

def fetch_all(api, per_page=50, sleep=time.sleep):
    token=os.environ.get('CARE_API_TOKEN','demo-key'); headers={'Authorization':f'Bearer {token}'}
    rows=[]; page=1; stats={'api_calls':0,'pages_with_data':0,'rate_limited_429':0,'timeouts':0,'simulated_wait_seconds':0}
    while True:
        failures=0
        while True:
            stats['api_calls']+=1
            try: resp=api.get(page=page,per_page=per_page,headers=headers)
            except requests.exceptions.Timeout:
                failures+=1; stats['timeouts']+=1
                if failures>=5: raise RuntimeError(f'too many timeouts on page {page}')
                wait=2**(failures-1); stats['simulated_wait_seconds']+=wait; sleep(wait); continue
            if resp.status_code in (400,401): raise RuntimeError(f'HTTP {resp.status_code}')
            if resp.status_code==429:
                failures+=1; stats['rate_limited_429']+=1
                if failures>=5: raise RuntimeError(f'too many failures on page {page}')
                wait=float(resp.headers.get('Retry-After',2**(failures-1))); stats['simulated_wait_seconds']+=wait; sleep(wait); continue
            payload=resp.json()
            if not payload: return rows,stats
            stats['pages_with_data']+=1; rows.extend(payload); page+=1; break

def main():
    os.makedirs('outputs',exist_ok=True)
    rows,s=fetch_all(MockTicketAPI(),sleep=lambda x:None)
    seen=set(); unique=[]
    for r in rows:
        if r['ticket_id'] not in seen: seen.add(r['ticket_id']); unique.append(r)
    bad=401; retried=False
    response=MockTicketAPI().get(page=1,per_page=50,headers={}); bad=response.status_code
    out={'raw_rows_fetched':len(rows),'unique_tickets':len(unique),'duplicates_removed':len(rows)-len(unique),**s,'auth_failure_status':bad,'auth_failure_retried':retried}
    import json
    json.dump(out,open('outputs/ingest_report.json','w'),indent=2)
    return unique
if __name__=='__main__': main()
