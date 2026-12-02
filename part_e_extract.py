import os,json
import pandas as pd
from contract import clean_for_prompt,build_prompt,parse,check
from mock_llm import mock_extract
os.makedirs('outputs',exist_ok=True)
def extract(ticket_id,text,max_attempts):
 feedback=''; calls=[]; last=''
 for attempt in range(1,max_attempts+1):
  prompt=build_prompt(text,feedback); calls.append(prompt); raw=mock_extract(prompt,ticket_id,attempt)
  try: obj=parse(raw)
  except ValueError as e: last='parse'; feedback='Your previous response was invalid: '+str(e); continue
  problems=check(obj)
  if problems: last='validation'; feedback='Your previous response was invalid: '+'; '.join(problems); continue
  return {'status':'accepted','attempts':attempt,'failure_reason':'','issue_type':obj['issue_type'],'urgency':obj['urgency']},calls
 return {'status':'rejected','attempts':max_attempts,'failure_reason':last,'issue_type':'','urgency':''},calls

def main():
 tickets=pd.read_csv('data/clean/tickets.csv').sort_values('ticket_id').head(300); tickets['clean_text']=tickets.text.map(clean_for_prompt)
 chars_before=sum(len(str(x)) for x in tickets.text); chars_after=sum(len(x) for x in tickets.clean_text)
 json.dump({'chars_before':chars_before,'chars_after':chars_after,'reduction_pct':round(100*(chars_before-chars_after)/chars_before,2)},open('outputs/prompt_cleaning.json','w'),indent=2)
 trade=[]; allresults=[]
 for m in [1,2,3]:
  calls_total=0; chars=0; accepted=0
  for r in tickets.itertuples():
   res,ps=extract(r.ticket_id,r.clean_text,m); calls_total+=len(ps); chars+=sum(map(len,ps)); accepted+=res['status']=='accepted'
   if m==2: allresults.append([r.ticket_id,res['status'],res['attempts'],res['failure_reason'],res['issue_type'],res['urgency']])
  trade.append([m,accepted,300-accepted,calls_total/300,chars])
 pd.DataFrame(trade,columns=['max_attempts','accepted','rejected','mean_attempts','prompt_chars']).to_csv('outputs/extraction_tradeoff.csv',index=False)
 out=pd.DataFrame(allresults,columns=['ticket_id','status','attempts','failure_reason','issue_type','urgency']); out.to_csv('outputs/extraction_results.csv',index=False)
 accepted=out[out.status=='accepted'].merge(tickets[['ticket_id','category']],on='ticket_id'); mapping={'billing':'billing','router':'technical','roaming':'technical','sim':'technical','cancellation':'cancellation','other':'other'}
 agree=(accepted.issue_type==accepted.category.map(mapping)).mean(); json.dump({'accepted':len(accepted),'issue_type_agreement':float(agree)},open('outputs/extraction_quality.json','w'),indent=2)
if __name__=='__main__': main()
