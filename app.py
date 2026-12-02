import json
import streamlit as st
import pandas as pd
from guards import guard
from rag import retrieve,chunks
from mock_llm import hash_embed
import numpy as np
from mock_llm import FALLBACK,REFUSAL

@st.cache_resource
def load_config(): return json.load(open('outputs/rag_choice.json'))
@st.cache_resource
def load_chunk_store(strategy):
 ch=chunks(strategy); return ch,np.array([hash_embed(x[1]) for x in ch])
st.title('Airtel Care Desk')
if 'history' not in st.session_state: st.session_state.history=[]
question=st.text_input('Ask the care desk',key='question')
if st.button('Ask',key='ask'):
 decision=guard(question)
 if decision!='allow':
  outcome='Blocked: '+decision; st.warning(outcome)
 else:
  cfg=load_config(); store=load_chunk_store(cfg['strategy']); answer=retrieve(question,cfg['strategy'],cfg['k'],cfg['threshold'],store)
  outcome=answer
  if answer in (FALLBACK,REFUSAL): st.error(answer)
  else: st.success(answer)
 st.session_state.history.append({'question':question,'outcome':outcome})
st.sidebar.markdown('## History')
for item in st.session_state.history:
 st.sidebar.markdown('**Question:** '+item['question']); st.sidebar.markdown('**Outcome:** '+item['outcome']); st.sidebar.divider()
