import pandas as pd

def build_features(df):
    df=df.copy();dt=pd.to_datetime(df.order_date)
    df['order_month']=dt.dt.month;df['order_dayofweek']=dt.dt.dayofweek
    df['is_weekend']=(dt.dt.dayofweek>=5).astype(int)
    df['delay_min']=df.actual_delivery_min-df.promised_eta_min
    df['delay_ratio']=df.delay_min/df.promised_eta_min.clip(lower=1)
    df['value_per_item']=df.order_value_inr/df.items_count.clip(lower=1)
    df['distance_band']=pd.cut(df.delivery_distance_km,[-float('inf'),2,5,10,float('inf')],labels=['short','medium','long','very_long'])
    df['membership_level_code']=df.membership_level.map({'Basic':0,'Silver':1,'Gold':2})
    return pd.get_dummies(df,columns=['city_tier','cuisine_category','payment_mode','weather'],dtype=int)
