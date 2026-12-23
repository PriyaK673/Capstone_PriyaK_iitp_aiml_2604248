import pandas as pd

def read_orders(path='data/raw/orders.csv'):
    return pd.read_csv(path)

def read_tickets(path='data/raw/tickets.csv'):
    return pd.read_csv(path)

def audit_orders(df):
    return {'shape':df.shape,'dtypes':df.dtypes.astype(str).to_dict(),'missing':df.isna().sum().to_dict(),'duplicates':int(df.duplicated().sum()),'numeric_summary':df.describe().to_dict()}

def clean_orders(df):
    df=df.drop_duplicates().drop_duplicates('order_id').copy()
    df['order_date']=pd.to_datetime(df.order_date,format='%d-%m-%Y')
    for c in ['restaurant_rating','customer_age']:
        df[c]=df[c].fillna(df[c].median())
    q1,q3=df.order_value_inr.quantile([.25,.75]);iqr=q3-q1
    df['is_high_value_order']=(df.order_value_inr<q1-1.5*iqr)|(df.order_value_inr>q3+1.5*iqr)
    assert df.order_id.is_unique and not df.isna().any().any()
    return df
