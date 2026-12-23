import joblib,numpy as np,pandas as pd,torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
from sentence_transformers import SentenceTransformer
from src.text import preprocess,clean_text

def train_text():
    df=pd.read_csv('data/raw/tickets.csv');idx=np.arange(len(df))
    tr,te=train_test_split(idx,test_size=.2,stratify=df.category,random_state=42)
    pipe=Pipeline([('tfidf',TfidfVectorizer(preprocessor=preprocess)),('clf',LogisticRegression(max_iter=2000,random_state=42))])
    pipe.fit(df.ticket_text.iloc[tr],df.category.iloc[tr]);pred=pipe.predict(df.ticket_text.iloc[te]);joblib.dump(pipe,'models/ticket_tfidf_v1.pkl')
    report={'tfidf':classification_report(df.category.iloc[te],pred,output_dict=True),'tfidf_confusion':confusion_matrix(df.category.iloc[te],pred,labels=pipe.classes_).tolist()}
    torch.manual_seed(42);emb=SentenceTransformer('all-MiniLM-L6-v2').encode([clean_text(s) for s in df.ticket_text]);assert emb.shape[1]==384
    classes=sorted(df.category.unique());labels=np.array([classes.index(c) for c in df.category])
    net=nn.Sequential(nn.Linear(384,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,6))
    opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=1e-4);lossfn=nn.CrossEntropyLoss()
    x=torch.tensor(emb[tr],dtype=torch.float32);y=torch.tensor(labels[tr],dtype=torch.long);losses=[]
    for epoch in range(1,101):
        net.train();opt.zero_grad();logits=net(x);loss=lossfn(logits,y);loss.backward();opt.step()
        if epoch%10==0:losses.append({'epoch':epoch,'loss':float(loss.item())})
    net.eval()
    with torch.no_grad():pred=net(torch.tensor(emb[te],dtype=torch.float32)).argmax(1).numpy()
    torch.save({'state_dict':net.state_dict(),'classes':classes},'models/ticket_mlp_v1.pt')
    report.update({'losses':losses,'mlp':classification_report(labels[te],pred,output_dict=True),'mlp_confusion':confusion_matrix(labels[te],pred).tolist()})
    return report
