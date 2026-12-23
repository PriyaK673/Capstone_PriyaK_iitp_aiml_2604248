import joblib
import pandas as pd
from pathlib import Path
from src.features import build_features
RISK_THRESHOLD=float(Path('models/risk_threshold.txt').read_text()) if Path('models/risk_threshold.txt').exists() else .5

def load_model(version='v2'):
    if version not in ['v1','v2']:raise ValueError('Invalid version')
    return joblib.load(f'models/model_{version}.pkl')

def _probabilities(df):
    bundle=load_model();features=build_features(df)
    mapping=pd.read_csv('data/processed/customer_segments.csv')
    features=features.merge(mapping,on='customer_id',how='left')
    if features.segment.isna().any():raise ValueError('Unknown customer_id')
    from src.train import xy
    x=xy(features.assign(refund_requested=0))[0].reindex(columns=bundle['columns'],fill_value=0)
    return bundle['model'].predict_proba(x)[:,1]

def predict_one(order_dict):return float(_probabilities(pd.DataFrame([order_dict]))[0])

def predict_batch(input_csv,output_csv):
    df=pd.read_csv(input_csv);p=_probabilities(df)
    out=pd.DataFrame({'order_id':df.order_id,'risk_probability':p,'high_risk':p>=RISK_THRESHOLD})
    out.to_csv(output_csv,index=False);return out
