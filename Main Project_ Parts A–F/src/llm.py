from src.rag import retrieve
MIN_SCORE=.30 # Must be calibrated on 15 supplied questions.
def build_prompt(query,chunks,history=''):
    context='\n'.join(f"[{c['id']}] {c['text']}" for c in chunks) or 'INSUFFICIENT'
    return ('Goal:\nAnswer: '+query+'\nContext:\n'+context+'\nHistory:\n'+str(history)+'\nConstraint:\nOnly context, cite source, under 80 words; refuse if insufficient.\nFormat:\nAnswer [Pxx] or [MEMORY].\nExample:\nUPI takes 2 to 3 business days [P02].\nNo policy found for this question.')
def mock_llm(prompt):
    context=prompt.split('Context:\n',1)[-1].split('\nHistory:',1)[0].strip()
    if context=='INSUFFICIENT':return 'No policy found for this question.'
    import re
    m=re.match(r'\[(P\d{2}|MEMORY)\]\s*(.*)',context,re.S)
    return f'{m.group(2).split(chr(10)+"[",1)[0][:250]} [{m.group(1)}]' if m else 'No policy found for this question.'
def answer(query):
    r=retrieve(query);return mock_llm(build_prompt(query,r[:1] if r and r[0]['score']>=MIN_SCORE else []))
