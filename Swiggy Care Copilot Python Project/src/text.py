import re,math,joblib
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
stem=PorterStemmer()
def clean_text(s):
    s=str(s).lower();s=re.sub(r'https?://\S+|www\.\S+',' ',s)
    s=re.sub(r'@[\w]+|#[\w]+',' ',s);s=re.sub(r'order\s*#?\s*ord\d+',' ',s)
    return ' '.join(re.findall('[a-z]+',s))
def preprocess(s):return ' '.join(stem.stem(w) for w in clean_text(s).split() if w not in ENGLISH_STOP_WORDS)
def tfidf_manual(corpus,doc_index,term):
    docs=[preprocess(s).split() for s in corpus];term=stem.stem(term.lower());d=docs[doc_index]
    freq=sum(term in x for x in docs)
    return d.count(term)/len(d)*math.log(len(docs)/freq) if d and freq else 0.
def classify_ticket(text):
    m=joblib.load('models/ticket_tfidf_v1.pkl');p=m.predict_proba([text])[0]
    return str(m.classes_[p.argmax()]),float(p.max())
