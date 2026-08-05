"""Customer Retention Intelligence — full dashboard. Run: streamlit run app/streamlit_app.py"""
import streamlit as st, pandas as pd, numpy as np, joblib, os
import plotly.graph_objects as go, plotly.express as px
from plotly.subplots import make_subplots

st.set_page_config(page_title="Retention Intelligence", page_icon="🎯", layout="wide", initial_sidebar_state="expanded")
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@st.cache_data
def load_data(): return pd.read_csv(os.path.join(BASE,'data','telco_scored.csv'))
@st.cache_resource
def load_model(): return joblib.load(os.path.join(BASE,'models','churn_model.pkl'))

df=load_data(); bundle=load_model()
model,scaler,feats=bundle['model'],bundle['scaler'],bundle['features']
OPT_T=bundle.get('opt_threshold',0.5)
SEG_C={'Champions':'#34d399','At-Risk High-Value':'#f43f5e','Vulnerable New':'#fbbf24','Steady Low-Value':'#60a5fa'}
PLOT_BG=dict(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font_color='#e2e8f0',
             legend=dict(bgcolor='rgba(0,0,0,0)'))

st.markdown("""<style>
/* ---------- base ---------- */
.stApp{background:radial-gradient(circle at 15% -10%,#171d3d 0%,#0b1120 42%) fixed}
.block-container{padding-top:1.6rem;padding-bottom:3rem;max-width:1320px}
h1,h2,h3,h4,h5{color:#f1f5f9 !important;font-weight:700;letter-spacing:-.01em}
p,li,span{color:#cbd5e1}
[data-testid="stCaptionContainer"],.stCaption{color:#7c8aa8 !important}
hr{border-color:#1f2937 !important;margin:1.1rem 0}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:#0d1424;border-right:1px solid #1e293b}
[data-testid="stSidebar"] .stRadio > label{display:none}
[data-testid="stSidebar"] .stRadio > div{gap:3px}
[data-testid="stSidebar"] .stRadio > div > label{
  padding:10px 12px;border-radius:10px;transition:background .15s ease;width:100%;
  border:1px solid transparent;
}
[data-testid="stSidebar"] .stRadio > div > label:hover{background:#161f38;border-color:#233047}
[data-testid="stSidebar"] .stRadio > div > label > div:first-child{display:none}
[data-testid="stSidebar"] [data-testid="stMetric"]{
  background:#111827;border:1px solid #1f2937;border-radius:12px;padding:10px 14px;margin-bottom:8px;
}

/* ---------- hero banner ---------- */
.hero{background:linear-gradient(135deg,#241f5e 0%,#151c34 55%,#0b1120 100%);border:1px solid #332f78;
  border-radius:18px;padding:26px 30px;margin-bottom:22px;box-shadow:0 10px 32px -16px rgba(99,102,241,.45)}
.hero h1{margin:0;font-size:27px;background:linear-gradient(90deg,#c4b5fd,#67e8f9);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero p{margin:6px 0 0;color:#94a3b8;font-size:14px}

/* ---------- section headings ---------- */
.sec-head{display:flex;align-items:center;gap:9px;margin:2px 0 12px}
.sec-head .ico{font-size:18px;line-height:1}
.sec-head h3{margin:0;font-size:17px;color:#f1f5f9 !important}
.sec-head .desc{color:#64748b;font-size:12.5px;margin:2px 0 0 27px}

/* ---------- card containers (bordered st.container) ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]{
  background:#111827cc;border:1px solid #1f2937 !important;border-radius:16px !important;
  padding:8px 10px 4px !important;margin-bottom:20px;
}

/* ---------- metrics ---------- */
[data-testid="stMetricValue"]{color:#f8fafc;font-weight:800;font-size:1.65rem}
[data-testid="stMetricLabel"]{color:#94a3b8 !important;font-size:.78rem;text-transform:uppercase;letter-spacing:.04em}
[data-testid="stMetricDelta"]{font-weight:700}

/* ---------- widgets ---------- */
.stSelectbox label,.stSlider label,.stNumberInput label,.stMultiSelect label{
  color:#cbd5e1 !important;font-weight:600;font-size:.86rem}
[data-baseweb="select"]{border-radius:8px}

/* ---------- dataframe ---------- */
[data-testid="stDataFrame"]{border:1px solid #1f2937;border-radius:12px;overflow:hidden}

/* ---------- alerts ---------- */
.stAlert{border-radius:10px}

/* ---------- info grid (customer explorer) ---------- */
.info-card{background:#0f172a;border:1px solid #1f2937;border-radius:12px;padding:14px 16px}
.info-card .cap{color:#7c8aa8;font-size:11px;text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px}
.info-row{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px dashed #1e293b;font-size:13.5px}
.info-row:last-child{border-bottom:none}
.info-row .il{color:#8b98b5}
.info-row .iv{color:#f1f5f9;font-weight:600}
.play-badge{display:inline-block;background:linear-gradient(90deg,#312e81,#1e1b4b);border:1px solid #4338ca;
  color:#c4b5fd;padding:7px 14px;border-radius:10px;font-weight:700;font-size:15px;margin-bottom:10px}

/* ---------- segment card ---------- */
.seg-card{border-left:4px solid var(--c);padding:2px 0 2px 12px;margin-bottom:6px}
.seg-card b{font-size:14.5px}
</style>""",unsafe_allow_html=True)

def hero(t,s): st.markdown(f'<div class="hero"><h1>{t}</h1><p>{s}</p></div>',unsafe_allow_html=True)
def sec(title,icon="",desc=None):
    d=f'<div class="desc">{desc}</div>' if desc else ""
    st.markdown(f'<div class="sec-head"><span class="ico">{icon}</span><h3>{title}</h3></div>{d}',unsafe_allow_html=True)
def info_row(label,value): return f'<div class="info-row"><span class="il">{label}</span><span class="iv">{value}</span></div>'

with st.sidebar:
    st.markdown("### 🎯 Retention Intelligence")
    st.caption("Telco churn · 7,043 customers")
    st.divider()
    page=st.radio("Navigate",["📊 Executive Summary","🔬 Churn Analysis","👥 Segmentation","🤖 Model Performance","🔍 Customer Explorer","💰 Retention Planner"],label_visibility="collapsed")
    st.divider()
    st.metric("Portfolio Churn Rate",f"{df['ChurnFlag'].mean()*100:.1f}%")
    st.metric("Annual Revenue at Risk",f"${df['ValueAtRisk'].sum()/1e6:.2f}M")
    st.divider()
    st.caption(f"**Model:** {bundle['name']}")
    st.caption(f"**Optimal threshold:** {OPT_T:.2f}")

# ══ EXECUTIVE SUMMARY ══
if page.startswith("📊"):
    hero("Executive Summary","Portfolio-wide retention health at a glance")
    with st.container(border=True):
        sec("Key Portfolio Metrics","📌")
        c=st.columns(5)
        c[0].metric("Total Customers",f"{len(df):,}")
        c[1].metric("Churn Rate",f"{df['ChurnFlag'].mean()*100:.1f}%")
        c[2].metric("Monthly Revenue",f"${df['MonthlyCharges'].sum()/1000:.0f}K")
        c[3].metric("Avg Customer Value",f"${df['AnnualValue'].mean():.0f}/yr")
        c[4].metric("High-Risk Customers",f"{(df['ChurnProb']>=0.66).sum():,}")

    a,b=st.columns(2)
    with a:
        with st.container(border=True):
            sec("Revenue at Risk by Segment","💸")
            var=df.groupby('Segment')['ValueAtRisk'].sum().sort_values(ascending=True)
            fig=go.Figure(go.Bar(x=var.values,y=var.index,orientation='h',marker_color=[SEG_C[s] for s in var.index],
                text=[f'${v/1000:.0f}K' for v in var.values],textposition='outside'))
            fig.update_layout(**PLOT_BG,height=340,margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig,use_container_width=True)
    with b:
        with st.container(border=True):
            sec("Customer Risk Distribution","📈")
            fig=go.Figure(go.Histogram(x=df['ChurnProb'],nbinsx=30,marker_color='#a78bfa'))
            fig.add_vline(x=OPT_T,line_dash="dash",line_color="#34d399",annotation_text=f"optimal {OPT_T:.2f}")
            fig.update_layout(**PLOT_BG,height=340,margin=dict(l=10,r=10,t=10,b=10),xaxis_title="Churn Probability",yaxis_title="Customers")
            st.plotly_chart(fig,use_container_width=True)

    with st.container(border=True):
        sec("Recommended Actions Across Portfolio","✅",desc="How many customers fall into each recommended retention play")
        act=df['Action'].value_counts()
        fig=go.Figure(go.Bar(x=act.index,y=act.values,marker_color='#22d3ee',text=act.values,textposition='outside'))
        fig.update_layout(**PLOT_BG,height=320,margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig,use_container_width=True)

# ══ CHURN ANALYSIS ══
elif page.startswith("🔬"):
    hero("Churn Analysis","What drives customers to leave")
    dims=['Contract','InternetService','PaymentMethod','TechSupport','OnlineSecurity','PaperlessBilling']
    with st.container(border=True):
        sec("Churn Driver Breakdown","🔎")
        sel=st.selectbox("Break churn down by:",dims)
        a,b=st.columns([3,2])
        with a:
            ct=pd.crosstab(df[sel],df['Churn'],normalize='index')*100
            fig=go.Figure(go.Bar(x=ct.index.astype(str),y=ct['Yes'],marker_color='#f43f5e',text=[f'{v:.0f}%' for v in ct['Yes']],textposition='outside'))
            fig.update_layout(**PLOT_BG,height=380,title=f"Churn Rate by {sel}",yaxis_title="Churn %")
            st.plotly_chart(fig,use_container_width=True)
        with b:
            fig=go.Figure()
            for c,lab in [('No','Retained'),('Yes','Churned')]:
                fig.add_trace(go.Histogram(x=df[df['Churn']==c]['tenure'],name=lab,marker_color=('#22d3ee' if c=='No' else '#f43f5e'),opacity=0.65,nbinsx=25))
            fig.update_layout(**PLOT_BG,height=380,barmode='overlay',title="Tenure vs Churn",xaxis_title="Tenure (months)")
            st.plotly_chart(fig,use_container_width=True)

    with st.container(border=True):
        sec("Survival Curve","⏳",desc="% of customers still retained at each month of their lifetime")
        surv=[]
        for m in range(0,73):
            surv.append((df['tenure']>=m).mean()*100)
        fig=go.Figure(go.Scatter(x=list(range(73)),y=surv,fill='tozeroy',line_color='#60a5fa'))
        fig.update_layout(**PLOT_BG,height=320,xaxis_title="Tenure (months)",yaxis_title="% Retained")
        st.plotly_chart(fig,use_container_width=True)

# ══ SEGMENTATION ══
elif page.startswith("👥"):
    hero("Customer Segmentation","Four data-driven segments via RFM + K-Means")
    seg_stats=df.groupby('Segment').agg(Customers=('customerID','count'),ChurnRate=('ChurnFlag','mean'),
        AvgValue=('AnnualValue','mean'),TotalCLV=('ValueAtRisk','sum')).reset_index()
    seg_stats['ChurnRate']=(seg_stats['ChurnRate']*100).round(1)

    with st.container(border=True):
        sec("Segment Overview","🧩")
        cols=st.columns(4)
        for i,(_,r) in enumerate(seg_stats.iterrows()):
            with cols[i]:
                with st.container(border=True):
                    st.markdown(f"<div class='seg-card' style='--c:{SEG_C[r['Segment']]}'><b style='color:{SEG_C[r['Segment']]}'>{r['Segment']}</b></div>",unsafe_allow_html=True)
                    st.metric("Customers",f"{int(r['Customers']):,}")
                    st.metric("Churn Rate",f"{r['ChurnRate']:.0f}%")
                    st.metric("Avg Value",f"${r['AvgValue']:.0f}/yr")

    a,b=st.columns(2)
    with a:
        with st.container(border=True):
            sec("Tenure vs Lifetime Value","🗺️")
            fig=px.scatter(df.sample(min(2500,len(df))),x='tenure',y='TotalCharges',color='Segment',color_discrete_map=SEG_C,opacity=0.6)
            fig.update_layout(**PLOT_BG,height=400)
            st.plotly_chart(fig,use_container_width=True)
    with b:
        with st.container(border=True):
            sec("Portfolio Composition","🥧")
            fig=px.pie(seg_stats,values='Customers',names='Segment',color='Segment',color_discrete_map=SEG_C,hole=0.45)
            fig.update_layout(**PLOT_BG,height=400)
            st.plotly_chart(fig,use_container_width=True)

# ══ MODEL PERFORMANCE ══
elif page.startswith("🤖"):
    hero("Model Performance",f"{bundle['name']} — trained, tuned & evaluated")
    from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix,f1_score
    test=joblib.load(os.path.join(BASE,'models','_test.pkl'))
    Xte,yte=test['X_test'],test['y_test']
    proba=model.predict_proba(scaler.transform(Xte) if bundle['needs_scaling'] else Xte)[:,1]

    with st.container(border=True):
        sec("Evaluation Metrics","📐")
        c=st.columns(4)
        c[0].metric("ROC-AUC",f"{roc_auc_score(yte,proba):.3f}")
        c[1].metric("PR-AUC",f"{average_precision_score(yte,proba):.3f}")
        pred=(proba>=OPT_T).astype(int)
        c[2].metric("F1 (optimal t)",f"{f1_score(yte,pred):.3f}")
        c[3].metric("Recall (churners)",f"{((pred==1)&(yte==1)).sum()/(yte==1).sum()*100:.0f}%")

    a,b=st.columns(2)
    with a:
        with st.container(border=True):
            sec("ROC Curve","📉")
            from sklearn.metrics import roc_curve
            fpr,tpr,_=roc_curve(yte,proba)
            fig=go.Figure(); fig.add_trace(go.Scatter(x=fpr,y=tpr,line_color='#34d399',name='Model'))
            fig.add_trace(go.Scatter(x=[0,1],y=[0,1],line=dict(dash='dash',color='#64748b'),name='Random'))
            fig.update_layout(**PLOT_BG,height=380,xaxis_title="FPR",yaxis_title="TPR")
            st.plotly_chart(fig,use_container_width=True)
    with b:
        with st.container(border=True):
            sec("Confusion Matrix","🧮",desc=f"At the optimal decision threshold of {OPT_T:.2f}")
            cm=confusion_matrix(yte,pred)
            fig=go.Figure(go.Heatmap(z=cm,x=['Retained','Churned'],y=['Retained','Churned'],colorscale='Teal',text=cm,texttemplate="%{text}",textfont={"size":18}))
            fig.update_layout(**PLOT_BG,height=380,yaxis_title="Actual",xaxis_title="Predicted")
            st.plotly_chart(fig,use_container_width=True)

    st.info(f"The decision threshold was optimized to **{OPT_T:.2f}** (not the default 0.5) to maximize retention-campaign profit — trading some precision for the higher recall that matters when missing a churner is costly.")

# ══ CUSTOMER EXPLORER ══
elif page.startswith("🔍"):
    hero("Customer Explorer","Drill into any customer + what-if simulation")
    with st.container(border=True):
        cid=st.selectbox("Customer ID",df['customerID'].head(800).tolist())
        row=df[df['customerID']==cid].iloc[0]
        c1,c2,c3=st.columns([1,1,1])
        prob=row['ChurnProb']; color='#f43f5e' if prob>=0.66 else '#fbbf24' if prob>=0.33 else '#34d399'
        with c1:
            fig=go.Figure(go.Indicator(mode="gauge+number",value=prob*100,title={'text':"Churn Risk"},
                number={'suffix':'%','font':{'color':color,'size':40}},
                gauge={'axis':{'range':[0,100]},'bar':{'color':color},'bgcolor':'#1e293b',
                       'steps':[{'range':[0,33],'color':'#134e2a'},{'range':[33,66],'color':'#4a3410'},{'range':[66,100],'color':'#4c1d24'}]}))
            fig.update_layout(**PLOT_BG,height=300,margin=dict(l=10,r=10,t=40,b=10))
            st.plotly_chart(fig,use_container_width=True)
        with c2:
            st.markdown(
                '<div class="info-card"><div class="cap">Profile</div>'
                +info_row("Segment",row['Segment'])
                +info_row("Tenure",f"{row['tenure']} months")
                +info_row("Contract",row['Contract'])
                +info_row("Internet",row['InternetService'])
                +info_row("Monthly charge",f"${row['MonthlyCharges']:.2f}")
                +'</div>',unsafe_allow_html=True)
        with c3:
            st.markdown(
                '<div class="info-card"><div class="cap">Retention Play</div>'
                +f'<div class="play-badge">{row["Action"]}</div>'
                +info_row("Annual value",f"${row['AnnualValue']:.0f}")
                +info_row("Value at risk",f"${row['ValueAtRisk']:.0f}")
                +info_row("Risk band",row['RiskBand'])
                +info_row("Value band",row['ValueBand'])
                +'</div>',unsafe_allow_html=True)

    with st.container(border=True):
        sec("What-if Simulator","💡",desc="Adjust this customer's attributes to see the model's prediction shift")
        w1,w2,w3=st.columns(3)
        new_contract=w1.selectbox("Contract",['Month-to-month','One year','Two year'],index=['Month-to-month','One year','Two year'].index(row['Contract']))
        new_tenure=w2.slider("Tenure (months)",0,72,int(row['tenure']))
        new_monthly=w3.slider("Monthly charges",18.0,120.0,float(row['MonthlyCharges']))
        sim=row.copy(); sim['Contract']=new_contract; sim['tenure']=new_tenure; sim['MonthlyCharges']=new_monthly
        simdf=pd.DataFrame([sim])
        Xs=pd.get_dummies(simdf.drop(columns=[c for c in ['customerID','Churn','ChurnFlag','Cluster','Segment','TenureGroup','ChurnProb','AnnualValue','ValueAtRisk','RiskBand','ValueBand','Action'] if c in simdf.columns]),drop_first=True).reindex(columns=feats,fill_value=0)
        new_prob=model.predict_proba(scaler.transform(Xs) if bundle['needs_scaling'] else Xs)[:,1][0]
        delta=(new_prob-prob)*100
        st.divider()
        m1,m2,m3=st.columns(3)
        m1.metric("Original Risk",f"{prob*100:.0f}%")
        m2.metric("New Risk",f"{new_prob*100:.0f}%",f"{delta:+.0f}%",delta_color="inverse")
        m3.metric("Value Protected",f"${abs(delta/100*row['AnnualValue']):.0f}" if delta<0 else "$0")

# ══ RETENTION PLANNER ══
else:
    hero("Retention Planner","Simulate a campaign and optimize profit")
    with st.container(border=True):
        sec("Campaign Parameters","🎛️")
        c1,c2,c3=st.columns(3)
        thresh=c1.slider("Target churn prob ≥",0.2,0.9,float(round(OPT_T,2)),0.05)
        cost=c2.number_input("Cost per contact ($)",10,200,50)
        save_rate=c3.slider("Expected save rate",0.1,0.6,0.3,0.05)
        targets=df[df['ChurnProb']>=thresh]
        saved=(targets['ChurnProb']*targets['AnnualValue']*save_rate).sum()
        total_cost=len(targets)*cost; roi=(saved-total_cost)/total_cost*100 if total_cost else 0
        st.divider()
        m=st.columns(4)
        m[0].metric("Customers Targeted",f"{len(targets):,}")
        m[1].metric("Campaign Cost",f"${total_cost:,.0f}")
        m[2].metric("Revenue Saved",f"${saved:,.0f}")
        m[3].metric("ROI",f"{roi:.0f}%")
        if abs(thresh-OPT_T)<0.03: st.success(f"✓ You're at the profit-optimal threshold ({OPT_T:.2f}) the model recommends.")

    with st.container(border=True):
        sec("Cost vs Revenue","📊")
        fig=go.Figure(go.Bar(x=['Cost','Revenue Saved','Net Gain'],y=[total_cost,saved,saved-total_cost],
            marker_color=['#64748b','#34d399','#60a5fa'],text=[f'${v:,.0f}' for v in [total_cost,saved,saved-total_cost]],textposition='outside'))
        fig.update_layout(**PLOT_BG,height=360)
        st.plotly_chart(fig,use_container_width=True)

    with st.container(border=True):
        sec("Priority Outreach List","🏆",desc="Top 25 highest value-at-risk customers to prioritize")
        top=targets.nlargest(25,'ValueAtRisk')[['customerID','Segment','tenure','Contract','MonthlyCharges','ChurnProb','ValueAtRisk','Action']].copy()
        top['ChurnProb']=(top['ChurnProb']*100).round(0).astype(int).astype(str)+'%'
        top['ValueAtRisk']='$'+top['ValueAtRisk'].round(0).astype(int).astype(str)
        st.dataframe(top,use_container_width=True,hide_index=True)
