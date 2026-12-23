import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
COLS=['orders_last_90d','avg_order_value_inr','customer_tenure_days']

def build_segments(df,k=3):
    cust=df[['customer_id']+COLS].drop_duplicates('customer_id').copy()
    scaler=StandardScaler();x=scaler.fit_transform(cust[COLS]);stats=[]
    for n in range(2,7):
        m=KMeans(n_clusters=n,random_state=42,n_init=10).fit(x)
        stats.append({'k':n,'inertia':m.inertia_,'silhouette':silhouette_score(x,m.labels_)})
    m=KMeans(n_clusters=k,random_state=42,n_init=10).fit(x)
    cust['segment']=m.labels_;mapping=cust[['customer_id','segment']]
    joblib.dump({'scaler':scaler,'model':m},'models/segmenter.pkl')
    mapping.to_csv('data/processed/customer_segments.csv',index=False)
    return df.merge(mapping,on='customer_id'),pd.DataFrame(stats)
