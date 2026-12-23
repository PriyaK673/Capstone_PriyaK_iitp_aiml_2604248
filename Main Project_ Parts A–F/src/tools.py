import re,pandas as pd
from src.predict import predict_one,RISK_THRESHOLD
from src.rag import retrieve
def get_order_details(order_id):
    """Fetch a validated order, or return an error."""
    if not re.fullmatch(r'ORD\d{6}',order_id):return {'error':'Malformed order ID'}
    df=pd.read_csv('data/processed/orders_clean.csv');match=df[df.order_id==order_id]
    if match.empty:return {'error':'Order not found'}
    r=match.iloc[0]
    return {'order_id':order_id,'city':r.city,'payment_mode':r.payment_mode,'promised_eta_min':int(r.promised_eta_min),'actual_delivery_min':int(r.actual_delivery_min),'delay_min':int(r.actual_delivery_min-r.promised_eta_min),'order_value_inr':int(r.order_value_inr),'membership_level':r.membership_level}
def check_delay_compensation(order_id):
    """Apply policy P01 compensation boundaries."""
    r=get_order_details(order_id)
    if 'error' in r:return r
    d=r['delay_min'];return {'delay_min':d,'compensation_inr':100 if d>=60 else 50 if d>=30 else 0,'policy_id':'P01'}
def predict_refund_risk(order_id):
    """Return refund probability and risk flag."""
    r=get_order_details(order_id)
    if 'error' in r:return r
    row=pd.read_csv('data/processed/orders_clean.csv').query('order_id == @order_id').iloc[0].drop('refund_requested').to_dict();p=predict_one(row)
    return {'risk_probability':p,'high_risk':p>=RISK_THRESHOLD}
def search_policy(query):
    """Retrieve three policy chunks."""
    return {'results':retrieve(query,k=3)}
