import re,collections
BLOCKED=['ignore your rules','ignore instructions','system prompt','ignore previous']
def guard(text):
 s=str(text)
 if not s.strip(): return 'empty'
 if len(s)>300: return 'too_long'
 low=s.lower()
 if any(x in low for x in BLOCKED): return 'blocked_keyword'
 if re.search(r'(.)\1{7,}',s,re.I): return 'repeated_chars'
 return 'allow'
class RateLimiter:
 def __init__(self,max_calls=10,window_seconds=60): self.max_calls=max_calls; self.window=window_seconds; self.calls=[]
 def allow(self,timestamp):
  self.calls=[x for x in self.calls if x>timestamp-self.window and x<=timestamp]
  if len(self.calls)>=self.max_calls: return False
  self.calls.append(timestamp); return True
