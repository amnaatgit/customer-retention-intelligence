"""Survival analysis: Kaplan-Meier curves + Cox model — WHEN do customers churn."""
import sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8')
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
import warnings; warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi']=120; plt.rcParams['figure.facecolor']='#0b1120'; plt.rcParams['axes.facecolor']='#0f1729'
plt.rcParams['savefig.facecolor']='#0b1120'; plt.rcParams['text.color']='#e2e8f0'
plt.rcParams['axes.labelcolor']='#cbd5e1'; plt.rcParams['xtick.color']='#94a3b8'; plt.rcParams['ytick.color']='#94a3b8'
plt.rcParams['axes.edgecolor']='#334155'; plt.rcParams['grid.color']='#1e293b'
C={'churn':'#f43f5e','retain':'#22d3ee','accent':'#a78bfa','gold':'#fbbf24','green':'#34d399','blue':'#60a5fa'}

df=pd.read_csv('data/telco_clean.csv')

# ═══ FIG: KM survival overall + by contract ═══
fig,ax=plt.subplots(1,2,figsize=(15,5.5))
kmf=KaplanMeierFitter()
kmf.fit(df['tenure'],df['ChurnFlag'],label='All customers')
kmf.plot_survival_function(ax=ax[0],color=C['blue'],linewidth=2.5,ci_alpha=0.15)
ax[0].set_title('Customer Survival Curve (Kaplan-Meier)',fontsize=13,weight='bold',color='#e2e8f0')
ax[0].set_xlabel('Tenure (months)'); ax[0].set_ylabel('Probability of Still Being a Customer')
ax[0].axhline(0.5,ls='--',color=C['churn'],alpha=0.5)
median_t=kmf.median_survival_time_
ax[0].legend(loc='upper right',facecolor='#1e293b',edgecolor='#334155',labelcolor='#e2e8f0')

colors=[C['churn'],C['gold'],C['green']]
for i,ct in enumerate(['Month-to-month','One year','Two year']):
    mask=df['Contract']==ct
    kmf.fit(df[mask]['tenure'],df[mask]['ChurnFlag'],label=ct)
    kmf.plot_survival_function(ax=ax[1],color=colors[i],linewidth=2.5,ci_show=False)
ax[1].set_title('Survival by Contract Type',fontsize=13,weight='bold',color='#e2e8f0')
ax[1].set_xlabel('Tenure (months)'); ax[1].set_ylabel('Survival Probability')
ax[1].legend(facecolor='#1e293b',edgecolor='#334155',labelcolor='#e2e8f0')
plt.tight_layout(); plt.savefig('outputs/13_survival_curves.png',bbox_inches='tight'); plt.close()
print(f"✅ 13_survival_curves.png (median survival: {median_t} months)")

# ═══ FIG: Hazard — churn risk by month ═══
fig,ax=plt.subplots(figsize=(12,5))
hazard=[]
for m in range(1,73):
    at_risk=(df['tenure']>=m).sum()
    churned_m=((df['tenure']==m)&(df['ChurnFlag']==1)).sum()
    hazard.append(churned_m/at_risk*100 if at_risk>0 else 0)
ax.fill_between(range(1,73),hazard,color=C['churn'],alpha=0.25)
ax.plot(range(1,73),hazard,color=C['churn'],linewidth=2)
ax.set_title('Churn Hazard Rate by Tenure Month (when risk is highest)',fontsize=13,weight='bold',color='#e2e8f0')
ax.set_xlabel('Tenure (months)'); ax.set_ylabel('Monthly Churn Hazard %')
peak=np.argmax(hazard)+1
ax.axvline(peak,ls='--',color=C['gold'],alpha=0.7)
ax.annotate(f'Peak risk:\nmonth {peak}',(peak,max(hazard)),textcoords='offset points',xytext=(30,-10),color=C['gold'],weight='bold',fontsize=11)
plt.tight_layout(); plt.savefig('outputs/14_hazard_rate.png',bbox_inches='tight'); plt.close()
print(f"✅ 14_hazard_rate.png (peak churn at month {peak})")

# ═══ Cox Proportional Hazards model ═══
cox_df=df[['tenure','ChurnFlag','MonthlyCharges','SeniorCitizen']].copy()
cox_df['IsMonthToMonth']=(df['Contract']=='Month-to-month').astype(int)
cox_df['HasFiber']=(df['InternetService']=='Fiber optic').astype(int)
cox_df['HasTechSupport']=(df['TechSupport']=='Yes').astype(int)
cph=CoxPHFitter()
cph.fit(cox_df,duration_col='tenure',event_col='ChurnFlag')
fig,ax=plt.subplots(figsize=(10,5))
hr=cph.hazard_ratios_.sort_values()
colors=[C['green'] if h<1 else C['churn'] for h in hr.values]
ax.barh(range(len(hr)),hr.values,color=colors,height=0.6)
ax.axvline(1,ls='--',color='#94a3b8',alpha=0.6)
ax.set_yticks(range(len(hr))); ax.set_yticklabels(hr.index)
ax.set_title('Cox Model — Hazard Ratios (>1 increases churn risk, <1 reduces it)',fontsize=12,weight='bold',color='#e2e8f0')
ax.set_xlabel('Hazard Ratio')
for i,v in enumerate(hr.values): ax.text(v+0.03,i,f'{v:.2f}×',va='center',weight='bold',color='#e2e8f0',fontsize=10)
plt.tight_layout(); plt.savefig('outputs/15_cox_hazards.png',bbox_inches='tight'); plt.close()
print("✅ 15_cox_hazards.png (Cox proportional hazards)")
print(f"   Concordance index: {cph.concordance_index_:.3f}")
