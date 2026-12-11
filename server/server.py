from pathlib import Path
import json, joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from train_model import NUM,CAT,FEATURES
P=Path(__file__).resolve().parent
model=joblib.load(P/'model.joblib'); info=json.loads((P/'evaluation.json').read_text())
app=FastAPI(title='E-Commerce Purchase Prediction')
class Session(BaseModel):
    features: dict[str, int|float|str|bool]
@app.get('/health')
def health(): return {'status':'ok','model':info['model']}
@app.get('/model-info')
def model_info(): return info
@app.post('/predict')
def predict(session:Session):
    f=session.features
    if set(f)!=set(FEATURES): raise HTTPException(422,'Provide exactly the required features.')
    for k in NUM:
        v=f[k]; lo,hi=info['ranges'][k]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not lo<=v<=hi: raise HTTPException(422,f'{k} outside training range')
        if k in ['Administrative','Informational','ProductRelated'] and int(v)!=v: raise HTTPException(422,f'{k} must be an integer')
    for k in CAT:
        if f[k] not in info['categories'][k]: raise HTTPException(422,f'Unknown category: {k}')
    p=float(model.predict_proba(pd.DataFrame([f],columns=FEATURES))[0,1])
    return {'purchase':p,'no_purchase':1-p,'label':'Purchase' if p>=.5 else 'No purchase','uncertain':abs(p-.5)<.1}
