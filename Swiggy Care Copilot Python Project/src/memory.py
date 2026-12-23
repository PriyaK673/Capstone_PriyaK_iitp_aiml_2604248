import re
from src.rag import encoder,cosine_sim
MAX_CONTEXT_TOKENS=150
class Memory:
    def __init__(self):self.buffer=[];self.facts={};self.vector_turns=[]
    def add(self,role,text):
        self.buffer.append({'role':role,'text':text})
        if role=='user':
            for key,pat in [('name',r'\b(?:i am|my name is)\s+([A-Za-z]+)'),('city',r'\bfrom\s+([A-Za-z]+)'),('order_id',r'\b(ORD\d{6})\b')]:
                m=re.search(pat,text,re.I)
                if m:self.facts[key]=m.group(1)
            self.vector_turns.append({'turn':len(self.vector_turns)+1,'text':text,'vector':encoder().encode(text)})
    def recall(self,query,k=2):
        q=encoder().encode(query)
        return sorted([{'turn':t['turn'],'text':t['text'],'score':cosine_sim(q,t['vector'])} for t in self.vector_turns],key=lambda x:x['score'],reverse=True)[:k]
    def history_for_prompt(self):
        result=[];count=0
        for t in reversed(self.buffer):
            n=len(t['text'].split())
            if count+n>MAX_CONTEXT_TOKENS:break
            result.append(t);count+=n
        return list(reversed(result))
