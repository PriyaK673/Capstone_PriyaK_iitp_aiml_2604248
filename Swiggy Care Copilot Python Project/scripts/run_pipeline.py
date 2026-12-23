import json
from pathlib import Path
from src.data import read_orders,audit_orders,clean_orders
from src.features import build_features
from src.segments import build_segments
from src.train import train_all
from src.train_text import train_text
from src.rag import build_store

def report(name,data):Path('docs/'+name+'.md').write_text('# '+name+'\n\n```json\n'+json.dumps(data,indent=2,default=str)+'\n```\n')
def main():
    raw=read_orders();report('data_audit',audit_orders(raw))
    clean=clean_orders(raw);clean.to_csv('data/processed/orders_clean.csv',index=False)
    features=build_features(clean);features.to_csv('data/processed/orders_features.csv',index=False)
    joined,stats=build_segments(features);joined.to_csv('data/processed/orders_model.csv',index=False)
    report('modelling_report',{'segments':stats.to_dict('records'),'models':train_all(joined)})
    report('text_report',train_text());build_store();print('Core pipeline complete')
if __name__=='__main__':main()
