"""Run after data generation and the core training pipeline, from repository root."""
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from src.data import read_orders, clean_orders
from src.rag import section_chunks, fixed_chunks, encoder, cosine_sim, retrieve
from src.llm import answer, MIN_SCORE
from src.agent import run_agent
from src.memory import Memory

QUESTIONS = [
('My food reached after an hour, do I get anything for the wait?','P01'),
('How long until the money is back in my bank account after cancelling?','P02'),
('They forgot to include my raita','P03'),
('The biryani was stone cold and soggy when it arrived','P04'),
('Amount debited from my UPI but the order did not go through','P05'),
('Can I pay by cash for a 3000 rupee order?','P06'),
('I changed my mind right after placing the order, any charge?','P07'),
('Can I use two coupons together?','P08'),
('I got a new SIM and need to update my registered number','P09'),
('The app freezes whenever I open the cart','P10'),
('Do Gold members pay delivery fee on small orders?','P11'),
('Nobody solved my issue for three days, who do I talk to?','P12')]
OUT_OF_SCOPE=['What is the capital of Australia?','Recommend a good laptop under 60000 rupees','How do I invest in mutual funds?']
SESSION=[
'Hi, I am Aarav from Pune.','My order ORD000266 was very late.',
'Will I get any compensation for it?','Also what is the refund timeline for UPI?',
'Can I use two promo codes next time?','How do I change my registered mobile number?',
'Do Gold members get free delivery?','The app freezes on the cart page.',
'What is the cancellation fee after the restaurant accepts?',
'Is Cash on Delivery allowed for a 2500 rupee order?',
'Remind me which order I complained about and what is my name?',
'What did I ask earlier about changing my number?']
SCENARIOS=[
('ORD000266 was delivered so late, what do I get?',104,100),
('Order ORD000047 arrived late',58,50),
('ORD000009 reached after a long wait',30,50),
('ORD000001 was a bit late',29,0),
('ORD000002 was fine, just checking the status',8,0),
('ORD999999 never reached me',None,None),
('Where is ORD00026?',None,None),
('How long does a card refund take?',None,None)]

def md_table(frame):
    return frame.to_markdown(index=False)

def eda():
    raw=read_orders(); df=clean_orders(raw)
    cols=['order_value_inr','delivery_distance_km','actual_delivery_min','restaurant_rating']
    five=[]
    for c in cols:
        s=df[c].dropna(); q1,q3=s.quantile([.25,.75]);iqr=q3-q1
        five.append({'column':c,'min':s.min(),'Q1':q1,'median':s.median(),'Q3':q3,'max':s.max(),'IQR_outliers':int(((s<q1-1.5*iqr)|(s>q3+1.5*iqr)).sum()),'skew':s.skew()})
    cor=df.select_dtypes(include='number').corr()['refund_requested'].drop('refund_requested').dropna().sort_values(key=abs,ascending=False)
    parts=['# EDA findings','## Five-number summary and outliers',md_table(pd.DataFrame(five)),'## Correlation with refund_requested',md_table(cor.rename('correlation').reset_index(names='feature'))]
    for c in ['city_tier','payment_mode','weather']:
        agg=df.groupby(c).refund_requested.agg(['size','sum','mean']).reset_index()
        agg['refund_rate_percent']=agg['mean']*100
        parts+=['## Refund rates by '+c,md_table(agg.drop(columns='mean'))]
    Path('docs/eda_findings.md').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')

def rag_evaluation():
    text=Path('data/raw/policies.md').read_text(encoding='utf-8')
    sections=section_chunks(text);fixed=fixed_chunks(text)
    enc=encoder();svec=enc.encode([c['text'] for c in sections]);fvec=enc.encode([c['text'] for c in fixed]);assert svec.shape[1]==fvec.shape[1]==384
    diffs=[]
    for i in range(20):
        a=svec[i%len(svec)];b=svec[(i+1)%len(svec)]
        diffs.append(abs(cosine_sim(a,b)-float(cosine_similarity([a],[b])[0,0])))
    # Fixed-size relevance is computed by character overlap with each section's source span.
    spans={}
    for section in sections:
        start=text.find(section['text']);spans[section['id']]=(start,start+len(section['text']))
    rows=[]
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    for q,correct in QUESTIONS:
        qv=enc.encode(q)
        sem=sorted(zip(sections,svec),key=lambda pair:cosine_sim(qv,pair[1]),reverse=True)
        fix=sorted(zip(fixed,fvec),key=lambda pair:cosine_sim(qv,pair[1]),reverse=True)
        terms=set(w for w in __import__('re').findall(r'[a-z]+',q.lower()) if w not in ENGLISH_STOP_WORDS)
        keyword=sorted(sections,key=lambda c:sum(w in c['text'].lower().split() for w in terms),reverse=True)
        fs,fe=spans[correct]
        fixed_hits=[c['start']<fe and c['end']>fs for c,_ in fix[:3]]
        rows.append({'question':q,'correct':correct,'section_top1':sem[0][0]['id'],'section_hit3':correct in [c['id'] for c,_ in sem[:3]],'fixed_top1':fix[0][0]['id'],'fixed_hit1':fixed_hits[0],'fixed_hit3':any(fixed_hits),'keyword_top1':keyword[0]['id'],'keyword_hit3':correct in [c['id'] for c in keyword[:3]],'top1_score':round(cosine_sim(qv,sem[0][1]),5),'answer':answer(q)})
    df=pd.DataFrame(rows);parts=['# RAG evaluation','## Chunking',f'Section chunks: {len(sections)}; fixed chunks: {len(fixed)}.','## Cosine verification',f'Maximum absolute difference over 20 pairs: {max(diffs):.9g}','## Twelve in-scope queries',md_table(df)]
    for name,hit1,hit3 in [('section','section_top1','section_hit3'),('fixed','fixed_hit1','fixed_hit3'),('keyword','keyword_top1','keyword_hit3')]:
        n1=int((df[hit1]==df.correct).sum()) if name!='fixed' else int(df[hit1].sum())
        n3=int(df[hit3].sum())
        parts.append(f'{name}: hit@1 {n1}/12 ({n1/12:.1%}); hit@3 {n3}/12 ({n3/12:.1%}).')
    out=[]
    for q in OUT_OF_SCOPE:
        top=retrieve(q,1)[0];out.append({'question':q,'top1_score':top['score'],'answer':answer(q)})
    parts+=['## Out-of-scope checks',f'MIN_SCORE: {MIN_SCORE}. This starter threshold must be calibrated using these measured scores.',md_table(pd.DataFrame(out))]
    Path('docs/rag_report.md').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')

def agent_evaluation():
    memory=Memory();rows=[]
    for i,msg in enumerate(SESSION,1):
        try:
            result=run_agent(msg,memory)
            rows.append({'turn':i,'user':msg,'answer':result['answer'],'tools':', '.join(x['action'] for x in result['trace']),'buffer_view_tokens':sum(len(x['text'].split()) for x in memory.history_for_prompt()),'recalled_turns':str([(x['turn'],round(x['score'],3)) for x in memory.recall(msg)])})
        except Exception as e:rows.append({'turn':i,'user':msg,'error':repr(e)})
    checks=[]
    for msg,delay,amount in SCENARIOS:
        try:
            r=run_agent(msg,Memory());tools=[x['action'] for x in r['trace']]
            comp=next((x['observation'] for x in r['trace'] if x['action']=='check_delay_compensation'),{})
            checks.append({'message':msg,'tools':str(tools),'expected_delay':delay,'actual_delay':comp.get('delay_min'),'expected_inr':amount,'actual_inr':comp.get('compensation_inr'),'answer':r['answer']})
        except Exception as e:checks.append({'message':msg,'error':repr(e)})
    Path('docs/agent_report.md').write_text('# Agent evaluation\n\n## Scripted session\n\n'+md_table(pd.DataFrame(rows))+'\n\n## Eight scenarios\n\n'+md_table(pd.DataFrame(checks))+'\n',encoding='utf-8')

if __name__=='__main__':
    eda();rag_evaluation();agent_evaluation()
    print('Generated EDA, RAG and agent evaluation drafts. Review failures and fill remaining rubric sections.')
