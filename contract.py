import json
from mock_llm import FALLBACK,REFUSAL
CONTRACT={'reasoning':'string','customer_name':'string or null','product':'string or null','issue_type':['billing','technical','cancellation','other'],'urgency':['urgent','normal','low'],'refund_requested':'boolean','amount_inr':'number or null'}
def clean_for_prompt(text): return ' '.join(str(text).replace('!','').split())
def build_prompt(text,feedback=''):
 return 'You are a ticket extraction assistant. Write only valid JSON following this contract.\nCONTRACT: '+json.dumps(CONTRACT,sort_keys=True)+'\n'+(feedback+'\n' if feedback else '')+'MESSAGE: '+clean_for_prompt(text)
def parse(raw):
 try: obj=json.loads(raw)
 except Exception as e: raise ValueError('parse: response is not strict JSON') from e
 if not isinstance(obj,dict): raise ValueError('parse: JSON must be an object')
 return obj
def check(result):
 problems=[]
 for k in CONTRACT:
  if k not in result: problems.append('missing key '+k); continue
  v=result[k]
  if k=='reasoning': ok=isinstance(v,str) and len(v.split())>0
  elif k in ('customer_name','product'): ok=v is None or isinstance(v,str)
  elif k in ('issue_type','urgency'): ok=v in CONTRACT[k]
  elif k=='refund_requested': ok=isinstance(v,bool)
  else: ok=v is None or (isinstance(v,(int,float)) and not isinstance(v,bool))
  if not ok: problems.append('invalid type or value for '+k)
 return problems
