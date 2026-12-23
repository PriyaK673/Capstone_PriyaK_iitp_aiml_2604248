import json,re,numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
_MODEL=None
def encoder():
    global _MODEL
    if _MODEL is None:_MODEL=SentenceTransformer('all-MiniLM-L6-v2')
    return _MODEL
def section_chunks(text):
    return [{'id':re.search(r'P\d{2}',p).group(),'text':p.strip()} for p in re.split(r'(?=^## P\d{2} - )',text,flags=re.M) if re.search(r'^## P\d{2}',p.strip())]
def fixed_chunks(text,size=200):return [{'id':str(i),'text':text[i:i+size],'start':i,'end':min(i+size,len(text))} for i in range(0,len(text),size)]
def cosine_sim(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den else 0.
def build_store():
    chunks=section_chunks(Path('data/raw/policies.md').read_text());v=encoder().encode([c['text'] for c in chunks]);assert v.shape[1]==384
    Path('data/processed/policy_chunks.json').write_text(json.dumps(chunks));np.save('data/processed/policy_vectors.npy',v)
def retrieve(query,k=3,store=None):
    chunks=json.loads(Path('data/processed/policy_chunks.json').read_text());v=np.load('data/processed/policy_vectors.npy');q=encoder().encode(query)
    scores=[cosine_sim(q,row) for row in v]
    return [{**chunks[i],'score':scores[i]} for i in np.argsort(scores)[::-1][:k]]
