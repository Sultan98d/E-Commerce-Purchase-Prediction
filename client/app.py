import os
from pathlib import Path
import pandas as pd
import requests
import streamlit as st
import altair as alt

st.set_page_config(page_title='E-Commerce Purchase Prediction', page_icon='📊', layout='wide')
URL = os.getenv('API_URL', 'http://127.0.0.1:8000').rstrip('/')
try:
    URL = os.getenv('API_URL') or st.secrets.get('API_URL', URL)
except (FileNotFoundError, KeyError):
    pass
URL = URL.rstrip('/')
BLUE, TEAL, GRAY = '#2563eb', '#087f8c', '#64748b'
MONTHS = ['Jan','Feb','Mar','Apr','May','June','Jul','Aug','Sep','Oct','Nov','Dec']
@st.cache_data
def data():
    return pd.read_csv(Path(__file__).resolve().parents[1] / 'data/online_shoppers_intention.csv')

def api(path, payload=None):
    r = requests.get(URL+path, timeout=10) if payload is None else requests.post(URL+path, json=payload, timeout=15)
    r.raise_for_status()
    return r.json()

def show(chart):
    st.altair_chart(chart.configure_view(stroke=None).configure_axis(labelFontSize=12,titleFontSize=13), use_container_width=True)

def pct_axis(field,title):
    return alt.Y(field+':Q',title=title,scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%'))

st.markdown('**COMMERCE INTELLIGENCE / DECISION LAB**')
st.title('E-Commerce Purchase Prediction')
st.caption('Explore historical behavior • Estimate purchase propensity • Audit model reliability')
try:
    health=api('/health'); info=api('/model-info')
except (requests.RequestException, ValueError):
    st.error('Model server unavailable. Start FastAPI and refresh this page. No prediction has been generated.')
    st.stop()
raw=data(); m=info['metrics']; cm=info['confusion']
st.sidebar.success('Model server connected')
st.sidebar.caption('Historical UCI data · Research prototype')
page=st.sidebar.radio('Workspace',['Overview','Session simulator','Model audit','Responsible use'])
st.sidebar.caption('Not a live customer tracking or automated targeting tool.')
if page=='Overview':
    st.header('01 / Historical commerce patterns')
    months=st.multiselect('Observation months', [x for x in MONTHS if x in raw.Month.unique()],default=[x for x in MONTHS if x in raw.Month.unique()])
    d=raw[raw.Month.isin(months)]
    if d.empty:
        st.warning('Select at least one month.'); st.stop()
    a,b,c=st.columns(3); a.metric('Sessions',f'{len(d):,}'); b.metric('Purchases',f'{int(d.Revenue.sum()):,}'); c.metric('Observed conversion',f'{d.Revenue.mean():.1%}')
    st.caption(f'{len(d):,} of {len(raw):,} original sessions. Descriptive analysis includes duplicate rows; not causal evidence.')
    g=d.groupby('Month').Revenue.agg(rate='mean',sessions='size').reset_index()
    left,right=st.columns(2)
    with left:
        st.subheader('Conversion by month')
        show(alt.Chart(g).mark_bar(color=TEAL).encode(x=alt.X('Month:N',sort=MONTHS,title='Month'),y=pct_axis('rate','Observed purchase rate'),tooltip=['Month','sessions',alt.Tooltip('rate:Q',format='.1%')]).properties(height=290))
    with right:
        st.subheader('Traffic by month')
        show(alt.Chart(g).mark_bar(color=BLUE).encode(x=alt.X('Month:N',sort=MONTHS,title='Month'),y=alt.Y('sessions:Q',title='Sessions'),tooltip=['Month','sessions']).properties(height=290))
    st.subheader('Visitor segments')
    g=d.groupby('VisitorType').Revenue.agg(rate='mean',sessions='size').reset_index()
    bars=alt.Chart(g).mark_bar(color=TEAL).encode(y=alt.Y('VisitorType:N',title='Visitor type',sort='-x'),x=alt.X('rate:Q',title='Observed purchase rate',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%')),tooltip=['VisitorType','sessions',alt.Tooltip('rate:Q',format='.1%')])
    show((bars+bars.mark_text(align='left',dx=5,color=GRAY).encode(text=alt.Text('rate:Q',format='.1%'))).properties(height=150))
    st.dataframe(g.assign(rate=g.rate.map(lambda x:f'{x:.1%}')).rename(columns={'rate':'Purchase rate','sessions':'Sessions'}),hide_index=True)
    st.caption('Small segments can have unstable rates. Compare sample sizes before interpreting differences.')
elif page=='Session simulator':
    st.header('02 / Purchase propensity simulator')
    st.write('Estimate the outcome of an observation window before the purchase outcome is known. Historical completed sessions are only a proxy; live partial-session performance is untested.')
    names={'typical':'High-score historical example','uncertain':'Close decision example','false_negative':'Missed purchase example'}
    preset=st.selectbox('Start with a historical test example',list(names),format_func=names.get)
    default=info['examples'][preset]['features']; f={}
    with st.form('session_'+preset):
        left,right=st.columns(2)
        with left:
            st.markdown('**Browsing behavior**')
            for k,(lo,hi) in info['ranges'].items():
                label=k.replace('_',' ').replace('ProductRelated','Product pages')+(' (seconds)' if 'Duration' in k else '')
                if k in ['Administrative','Informational','ProductRelated']:
                    f[k]=st.number_input(label,int(lo),int(hi),int(default[k]),key=preset+k)
                else:
                    f[k]=st.number_input(label,float(lo),float(hi),float(default[k]),format='%.8f',key=preset+k)
        with right:
            st.markdown('**Session context**')
            for k,opts in info['categories'].items():
                f[k]=st.selectbox(k,opts,index=opts.index(default[k]),key=preset+k)
        submit=st.form_submit_button('Estimate purchase probability',type='primary')
    if submit:
        try:
            result=api('/predict',{'features':f})
            p=result['purchase']; a,b,c=st.columns(3); a.metric('Purchase',f'{p:.2%}'); b.metric('No purchase',f'{1-p:.2%}'); c.metric('Model label',result['label'])
            probs=pd.DataFrame({'Outcome':['Purchase','No purchase'],'Probability':[p,1-p]})
            bars=alt.Chart(probs).mark_bar().encode(y=alt.Y('Outcome:N',title=None),x=alt.X('Probability:Q',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%')),color=alt.Color('Outcome:N',scale=alt.Scale(domain=['Purchase','No purchase'],range=[TEAL,GRAY]),legend=None),tooltip=[alt.Tooltip('Probability:Q',format='.2%')])
            show(bars.properties(height=130))
            if result['uncertain']: st.warning('Close decision: estimated purchase probability is near the 50% threshold. Do not treat the label as reliable.')
            else: st.info('Outside the close-decision band; this is still an estimate, not a guarantee.')
            if all(f[k]==default[k] for k in f):
                actual=info['examples'][preset]['actual']; st.write('Historical outcome: **'+('Purchase' if actual else 'No purchase')+'**. '+('Correct classification.' if (p>=.5)==bool(actual) else 'Incorrect classification: a concrete model failure.'))
        except (requests.RequestException,ValueError): st.error('Prediction unavailable. Check the server and input values, then retry.')
    st.caption('Category codes are anonymized. The 40–60% close-decision band is a heuristic, not a confidence interval.')
elif page=='Model audit':
    st.header('03 / Model performance and reliability')
    st.caption(f"{info['model']} · Held-out test: {info['test_rows']:,} profiles · Classification threshold: 50%")
    cols=st.columns(4)
    for col,k,label in zip(cols,['roc_auc','average_precision','precision','recall'],['ROC-AUC','Average precision','Precision','Recall']): col.metric(label,f'{m[k]:.1%}')
    st.warning(f'Missed {cm[1][0]} of {sum(cm[1])} actual purchases. Low recall makes this unsuitable for automated purchase detection.')
    l,r=st.columns(2)
    with l:
        st.subheader('Model selection · training CV')
        g=pd.DataFrame({'Model':list(info['cv_ap']),'AP':list(info['cv_ap'].values())})
        show(alt.Chart(g).mark_bar(color=TEAL).encode(y=alt.Y('Model:N',sort='-x'),x=alt.X('AP:Q',title='Mean average precision',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%')),tooltip=['Model',alt.Tooltip('AP:Q',format='.2%')]).properties(height=220))
    with r:
        st.subheader('Confusion matrix · test counts')
        g=pd.DataFrame([{'Actual':a,'Predicted':b,'Count':cm[i][j]} for i,a in enumerate(['No purchase','Purchase']) for j,b in enumerate(['No purchase','Purchase'])])
        base=alt.Chart(g).encode(x=alt.X('Predicted:N',axis=alt.Axis(labelAngle=0)),y='Actual:N')
        show((base.mark_rect().encode(color=alt.Color('Count:Q',scale=alt.Scale(scheme='blues')),tooltip=['Actual','Predicted','Count'])+base.mark_text(fontSize=18).encode(text='Count:Q',color=alt.condition('datum.Count > 1000',alt.value('white'),alt.value('#172554')))).properties(height=220))
    l,r=st.columns(2)
    for col,title,values,x,y,xt,yt in [(l,'ROC curve',info['roc'],'fpr','tpr','False positive rate','True positive rate'),(r,'Calibration curve',info['calibration'],'predicted','observed','Mean predicted probability','Observed purchase rate')]:
        with col:
            st.subheader(title)
            enc=dict(x=alt.X(x+':Q',title=xt,scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%')),y=pct_axis(y,yt))
            diag=pd.DataFrame({x:[0,1],y:[0,1]})
            show((alt.Chart(diag).mark_line(strokeDash=[5,5],color=GRAY).encode(**enc)+alt.Chart(pd.DataFrame(values)).mark_line(point=True,color=BLUE).encode(**enc,tooltip=[alt.Tooltip(x+':Q',format='.2%'),alt.Tooltip(y+':Q',format='.2%')])).properties(height=300))
    st.caption('Calibration is evaluated on historical held-out profiles; the dashed line is the ideal reference. ROC dashed line represents random ranking.')
    st.dataframe(pd.DataFrame({'Metric':list(m),'Value':[f'{v:.4f}' for v in m.values()]}),hide_index=True)
    st.write(f"Majority-only accuracy: {1-info['test_prevalence']:.2%}. Model accuracy: {m['accuracy']:.2%}. Accuracy alone is misleading.")
else:
    st.header('04 / Responsible use and methodology')
    st.markdown('''**Intended audience:** e-commerce managers and marketing analysts exploring historical behavior and model limitations.

**Not intended for:** individual targeting, pricing, eligibility decisions or live tracking. No causal claims or guaranteed outcomes.

**Data:** UCI Online Shoppers Purchasing Intention, historical single-site sessions. Category codes are anonymized. PageValues, BounceRates and ExitRates are excluded to reduce potential outcome-related leakage. Remaining session summaries are not validated at an earlier live prediction time.

**Evaluation:** identical retained feature profiles are deduplicated; conflicting labels are excluded. Stratified train/test split; model selection by training cross-validation average precision; sigmoid calibration on training folds. Test metrics are descriptive of the held-out historical sample, not future performance.

**Uncertainty:** class probabilities are estimates. The close-decision band is heuristic. Low recall and imperfect calibration limit individual predictions.''')
    st.write(f"Original rows: {info['raw_rows']:,} · Retained profiles: {info['retained']:,} · Training: {info['train_rows']:,} · Test: {info['test_rows']:,}")
    st.markdown('[UCI dataset and license](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)')
