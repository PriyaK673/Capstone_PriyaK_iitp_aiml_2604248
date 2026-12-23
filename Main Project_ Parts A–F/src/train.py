import joblib
import pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score,GridSearchCV,RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score,f1_score,confusion_matrix
DROP=['refund_requested','order_id','customer_id','order_date','city','cuisine_category','membership_level','payment_mode','weather','distance_band']

def xy(df):
    x=pd.get_dummies(df.drop(columns=DROP,errors='ignore'),columns=['segment'],dtype=int)
    return x.astype(float),df.refund_requested.astype(int)

def train_all(df):
    x,y=xy(df);a,b,c,d=train_test_split(x,y,test_size=.2,stratify=y,random_state=42)
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    models={'logistic':Pipeline([('scaler',StandardScaler()),('model',LogisticRegression(max_iter=1500,random_state=42))]),'forest':RandomForestClassifier(n_estimators=150,oob_score=True,random_state=42),'xgboost':XGBClassifier(n_estimators=150,eval_metric='logloss',random_state=42)}
    scores=[]
    for name,m in models.items():
        cvscore=cross_val_score(m,a,c,cv=cv,scoring='roc_auc').mean();m.fit(a,c)
        scores.append({'model':name,'cv_auc':float(cvscore),'test_auc':float(roc_auc_score(d,m.predict_proba(b)[:,1]))})
    baseline=max(scores,key=lambda s:s['cv_auc'])['model']
    joblib.dump({'model':models[baseline],'columns':list(a.columns)},'models/model_v1.pkl')
    rf=GridSearchCV(RandomForestClassifier(random_state=42),{'n_estimators':[100,150,200],'max_depth':[5,10,None]},cv=cv,scoring='roc_auc');rf.fit(a,c)
    xgb=RandomizedSearchCV(XGBClassifier(eval_metric='logloss',random_state=42),{'n_estimators':[100,150,200],'max_depth':[2,3,5],'learning_rate':[.03,.07,.1]},n_iter=8,random_state=42,cv=cv,scoring='roc_auc');xgb.fit(a,c)
    champ=max([rf,xgb],key=lambda z:z.best_score_).best_estimator_
    joblib.dump({'model':champ,'columns':list(a.columns)},'models/model_v2.pkl')
    p=champ.predict_proba(b)[:,1];thresholds=[]
    for t in [.2,.3,.4,.5]:
        tn,fp,fn,tp=confusion_matrix(d,p>=t).ravel()
        thresholds.append({'threshold':t,'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'cost_inr':int(fp*15+fn*120),'f1':float(f1_score(d,p>=t))})
    pd.DataFrame(thresholds).to_csv('data/processed/thresholds.csv',index=False)
    chosen=min(thresholds,key=lambda r:r['cost_inr'])['threshold']
    open('models/risk_threshold.txt','w').write(str(chosen))
    return {'baselines':scores,'rf_params':rf.best_params_,'xgb_params':xgb.best_params_,'thresholds':thresholds,'champion_test_auc':float(roc_auc_score(d,p))}
