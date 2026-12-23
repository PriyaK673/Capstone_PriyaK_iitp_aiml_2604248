from typing import Any
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from src.predict import predict_one,RISK_THRESHOLD
from src.text import classify_ticket
from src.agent import run_agent
from src.memory import Memory
app=FastAPI(title='Swiggy Care Copilot');SESSIONS={}
class RiskInput(BaseModel):order:dict[str,Any]
class TicketInput(BaseModel):text:str=Field(min_length=1)
class AskInput(BaseModel):message:str=Field(min_length=1);session_id:str=Field(min_length=1)
@app.get('/health')
def health():return {'status':'ok','model_version':'v2'}
@app.post('/predict-risk')
def risk(body:RiskInput):
    try:
        p=predict_one(body.order);return {'risk_probability':p,'threshold':RISK_THRESHOLD,'high_risk':p>=RISK_THRESHOLD}
    except (KeyError,ValueError,FileNotFoundError) as e:raise HTTPException(422,str(e))
@app.post('/triage')
def triage(body:TicketInput):
    if not body.text.strip():raise HTTPException(422,'Empty text')
    c,p=classify_ticket(body.text);return {'category':c,'confidence':p}
@app.post('/ask')
def ask(body:AskInput):
    if not body.message.strip():raise HTTPException(422,'Empty message')
    return run_agent(body.message,SESSIONS.setdefault(body.session_id,Memory()))
