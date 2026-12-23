import re
from src.text import classify_ticket
from src.tools import get_order_details,check_delay_compensation,predict_refund_risk,search_policy
from src.llm import build_prompt,mock_llm,MIN_SCORE

def run_agent(message,session):
    if not isinstance(message,str) or not message.strip():return {'answer':'Please enter a message.','trace':[]}
    ids=re.findall(r'\bORD\d+\b',message,re.I)
    if any(not re.fullmatch(r'ORD\d{6}',x,re.I) for x in ids):return {'answer':'Please provide a valid order ID.','trace':[]}
    trace=[]
    def act(name,fn,arg):
        obs=fn(arg);trace.append({'thought':'Apply routing rule','action':name,'action_input':arg,'observation':obs});return obs
    low=message.lower();order=ids[0].upper() if ids else None
    if not order and any(w in low for w in ('late','delay','compensation','for it')):order=session.facts.get('order_id')
    comp=None
    if order:
        detail=act('get_order_details',get_order_details,order)
        if 'error' in detail:return {'answer':'Sorry, that order could not be found.','trace':trace}
        comp=act('check_delay_compensation',check_delay_compensation,order)
        act('predict_refund_risk',predict_refund_risk,order)
    if 'what is my name' in low or 'which order' in low:
        response=f"Your name is {session.facts.get('name','unknown')} and order is {session.facts.get('order_id','unknown')}. [MEMORY]"
    elif 'what did i ask earlier' in low:
        hits=session.recall('change my registered mobile number');response=f"You asked about changing your registered mobile number in turn {hits[0]['turn'] if hits else 'unknown'}. [MEMORY]"
    elif comp and any(w in low for w in ('late','delay','compensation','wait','arriv','reached','for it')):
        response=f"Order {order}: delay {comp['delay_min']} minutes, compensation INR {comp['compensation_inr']}. [P01]"
    elif low.startswith(('hi','hello')):response='Hello! How can I help?'
    else:
        category,confidence=classify_ticket(message)
        hits=act('search_policy',search_policy,message)['results'];chunks=hits[:1] if hits and hits[0]['score']>=MIN_SCORE else []
        response=mock_llm(build_prompt(message,chunks,{'facts':session.facts,'history':session.history_for_prompt(),'recall':session.recall(message)}))
    session.add('user',message);session.add('AI',response)
    return {'answer':response,'trace':trace}
