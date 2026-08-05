"""Enhanced EDA: statistical tests + richer visuals."""
import sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8')
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import chi2_contingency, ttest_ind
import warnings; warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi']=120; plt.rcParams['font.family']='DejaVu Sans'
plt.rcParams['axes.facecolor']='#0f1729'; plt.rcParams['figure.facecolor']='#0b1120'
plt.rcParams['savefig.facecolor']='#0b1120'
plt.rcParams['text.color']='#e2e8f0'; plt.rcParams['axes.labelcolor']='#cbd5e1'
plt.rcParams['xtick.color']='#94a3b8'; plt.rcParams['ytick.color']='#94a3b8'
plt.rcParams['axes.edgecolor']='#334155'; plt.rcParams['grid.color']='#1e293b'
sns.set_style('darkgrid', {'axes.facecolor':'#0f1729','grid.color':'#1e293b'})
C = {'churn':'#f43f5e','retain':'#22d3ee','accent':'#a78bfa','gold':'#fbbf24','green':'#34d399'}

df = pd.read_csv('data/telco_churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
df['ChurnFlag'] = (df['Churn']=='Yes').astype(int)

# ═══ FIG 1: Executive overview (2x2) ═══
fig = plt.figure(figsize=(14,9))
gs = fig.add_gridspec(2,2, hspace=0.32, wspace=0.25)
# donut
ax=fig.add_subplot(gs[0,0])
counts=df['Churn'].value_counts()
w,_,_=ax.pie(counts,labels=['Retained','Churned'],autopct='%1.1f%%',colors=[C['retain'],C['churn']],
    startangle=90,wedgeprops=dict(width=0.42,edgecolor='#0b1120',linewidth=2),textprops={'fontsize':12,'weight':'bold','color':'#e2e8f0'})
ax.set_title('Overall Churn Rate',fontsize=14,weight='bold',color='#e2e8f0',pad=12)
ax.text(0,0,f"{len(df):,}\ncustomers",ha='center',va='center',fontsize=13,weight='bold',color='#e2e8f0')
# revenue impact
ax=fig.add_subplot(gs[0,1])
rev_lost=df[df['Churn']=='Yes']['MonthlyCharges'].sum()
rev_kept=df[df['Churn']=='No']['MonthlyCharges'].sum()
bars=ax.bar(['Monthly Revenue\nRetained','Monthly Revenue\nLost to Churn'],[rev_kept,rev_lost],color=[C['retain'],C['churn']],width=0.6)
ax.set_title('Monthly Revenue Impact',fontsize=14,weight='bold',color='#e2e8f0',pad=12)
ax.set_ylabel('$ / month')
for b,v in zip(bars,[rev_kept,rev_lost]): ax.text(b.get_x()+b.get_width()/2,v+2000,f'${v/1000:.0f}K',ha='center',weight='bold',color='#e2e8f0')
# churn by tenure group
ax=fig.add_subplot(gs[1,0])
df['TenureGroup']=pd.cut(df['tenure'],[0,12,24,48,72],labels=['0-1yr','1-2yr','2-4yr','4-6yr'],include_lowest=True)
tg=df.groupby('TenureGroup')['ChurnFlag'].mean()*100
bars=ax.bar(range(len(tg)),tg.values,color=plt.cm.RdYlGn_r(tg.values/tg.values.max()),width=0.65)
ax.set_xticks(range(len(tg))); ax.set_xticklabels(tg.index)
ax.set_title('Churn Rate by Customer Age',fontsize=14,weight='bold',color='#e2e8f0',pad=12); ax.set_ylabel('Churn %')
for i,v in enumerate(tg.values): ax.text(i,v+0.8,f'{v:.0f}%',ha='center',weight='bold',color='#e2e8f0')
# contract
ax=fig.add_subplot(gs[1,1])
ct=pd.crosstab(df['Contract'],df['Churn'],normalize='index')*100
bars=ax.barh(range(len(ct)),ct['Yes'].values,color=plt.cm.RdYlGn_r(ct['Yes'].values/50),height=0.6)
ax.set_yticks(range(len(ct))); ax.set_yticklabels(ct.index)
ax.set_title('Churn Rate by Contract',fontsize=14,weight='bold',color='#e2e8f0',pad=12); ax.set_xlabel('Churn %')
for i,v in enumerate(ct['Yes'].values): ax.text(v+0.8,i,f'{v:.1f}%',va='center',weight='bold',color='#e2e8f0')
plt.savefig('outputs/01_churn_overview.png',bbox_inches='tight'); plt.close()
print("✅ 01_churn_overview.png")

# ═══ FIG 2: Statistical significance of churn drivers (chi-square) ═══
cat_cols=['gender','SeniorCitizen','Partner','Dependents','PhoneService','MultipleLines','InternetService',
          'OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies',
          'Contract','PaperlessBilling','PaymentMethod']
results=[]
for col in cat_cols:
    ct=pd.crosstab(df[col],df['Churn'])
    chi2,p,_,_=chi2_contingency(ct)
    # Cramér's V effect size
    n=ct.sum().sum(); v=np.sqrt(chi2/(n*(min(ct.shape)-1)))
    results.append({'Feature':col,'Chi2':chi2,'p':p,'CramersV':v})
res=pd.DataFrame(results).sort_values('CramersV',ascending=True)
fig,ax=plt.subplots(figsize=(11,8))
colors=[C['churn'] if p<0.05 else '#64748b' for p in res['p']]
bars=ax.barh(range(len(res)),res['CramersV'],color=colors,height=0.7)
ax.set_yticks(range(len(res))); ax.set_yticklabels(res['Feature'])
ax.set_title("Churn Driver Strength (Cramér's V) — red = statistically significant (p<0.05)",fontsize=13,weight='bold',color='#e2e8f0',pad=12)
ax.set_xlabel("Cramér's V (association strength)")
for i,(v,p) in enumerate(zip(res['CramersV'],res['p'])):
    ax.text(v+0.004,i,f"{v:.3f}",va='center',fontsize=9,color='#e2e8f0',weight='bold')
plt.savefig('outputs/02_churn_drivers.png',bbox_inches='tight'); plt.close()
res.to_csv('outputs/chi_square_tests.csv',index=False)
print("✅ 02_churn_drivers.png (chi-square + Cramér's V)")
print("   Top 3 drivers:", res.tail(3)['Feature'].tolist()[::-1])

# ═══ FIG 3: Numeric feature analysis with t-tests ═══
fig,ax=plt.subplots(1,3,figsize=(16,5))
for i,col in enumerate(['tenure','MonthlyCharges','TotalCharges']):
    for c,lab,col_c in [('No','Retained',C['retain']),('Yes','Churned',C['churn'])]:
        ax[i].hist(df[df['Churn']==c][col],bins=30,alpha=0.6,label=lab,color=col_c,edgecolor='none')
    t,p=ttest_ind(df[df['Churn']=='Yes'][col],df[df['Churn']=='No'][col])
    ax[i].set_title(f'{col}\n(t-test p={p:.2e})',fontsize=12,weight='bold',color='#e2e8f0')
    ax[i].set_xlabel(col); ax[i].legend()
plt.tight_layout(); plt.savefig('outputs/03_correlation.png',bbox_inches='tight'); plt.close()
print("✅ 03_correlation.png (with t-tests)")

df.to_csv('data/telco_clean.csv',index=False)
print("\n✅ Enhanced EDA complete")
