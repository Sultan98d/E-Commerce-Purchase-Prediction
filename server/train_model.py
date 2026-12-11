from pathlib import Path
import json, joblib, pandas as pd, numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, confusion_matrix, brier_score_loss, roc_curve, accuracy_score)
ROOT=Path(__file__).resolve().parent.parent
NUM=['Administrative','Administrative_Duration','Informational','Informational_Duration','ProductRelated','ProductRelated_Duration','SpecialDay']
CAT=['Month','OperatingSystems','Browser','Region','TrafficType','VisitorType','Weekend']
FEATURES=NUM+CAT

def train():
    raw=pd.read_csv(ROOT/'data/online_shoppers_intention.csv')
    # Group identical retained feature profiles by keeping one unambiguous profile; exclude conflicting labels.
    d=raw[FEATURES+['Revenue']].drop_duplicates()
    conflicts=d.duplicated(FEATURES,keep=False)
    d=d.loc[~conflicts].reset_index(drop=True)
    X=d[FEATURES]; y=d.Revenue.astype(int)
    a,b,c,e=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    prep=ColumnTransformer([('numeric',StandardScaler(),NUM),('category',OneHotEncoder(handle_unknown='ignore'),CAT)])
    candidates={'Dummy':DummyClassifier(strategy='prior'),'Logistic regression':LogisticRegression(max_iter=1500),'Random forest':RandomForestClassifier(n_estimators=120,min_samples_leaf=8,random_state=42,n_jobs=2)}
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    scores={name:float(cross_val_score(make_pipeline(prep,est),a,c,cv=cv,scoring='average_precision').mean()) for name,est in candidates.items()}
    name=max((k for k in scores if k!='Dummy'),key=scores.get)
    model=CalibratedClassifierCV(make_pipeline(prep,candidates[name]),method='sigmoid',cv=cv).fit(a,c)
    p=model.predict_proba(b)[:,1]; pred=(p>=.5).astype(int)
    fpr,tpr,_=roc_curve(e,p); obs,avg=calibration_curve(e,p,n_bins=8,strategy='quantile')
    metrics=dict(accuracy=accuracy_score(e,pred),precision=precision_score(e,pred,zero_division=0),recall=recall_score(e,pred),f1=f1_score(e,pred),roc_auc=roc_auc_score(e,p),average_precision=average_precision_score(e,p),brier=brier_score_loss(e,p))
    examples={}
    for key,idx in [('typical',int(np.argmax(p))),('uncertain',int(np.argmin(abs(p-.5)))),('false_negative',int(np.flatnonzero((e.to_numpy()==1)&(pred==0))[0]))]:
        examples[key]={'features':json.loads(b.iloc[idx].to_json()),'probability':float(p[idx]),'actual':int(e.iloc[idx])}
    info=dict(model=name,cv_ap=scores,metrics=metrics,confusion=confusion_matrix(e,pred,labels=[0,1]).tolist(),roc={'fpr':fpr.tolist(),'tpr':tpr.tolist()},calibration={'predicted':avg.tolist(),'observed':obs.tolist()},raw_rows=len(raw),raw_duplicates=int(raw.duplicated().sum()),missing=int(raw.isna().sum().sum()),retained=len(d),conflicting_rows=int(conflicts.sum()),train_rows=len(a),test_rows=len(b),test_prevalence=float(e.mean()),examples=examples,ranges={k:[float(a[k].min()),float(a[k].max())] for k in NUM},categories={k:sorted(a[k].unique().tolist()) for k in CAT})
    joblib.dump(model,ROOT/'server/model.joblib'); (ROOT/'server/evaluation.json').write_text(json.dumps(info,indent=2)); print(json.dumps({k:info[k] for k in ['model','cv_ap','metrics','confusion','retained','train_rows','test_rows','examples']},indent=2))
if __name__=='__main__': train()
