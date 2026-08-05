import sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8')
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns, joblib
import warnings; warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi']=120; plt.rcParams['figure.facecolor']='#0b1120'; plt.rcParams['axes.facecolor']='#0f1729'
plt.rcParams['savefig.facecolor']='#0b1120'; plt.rcParams['text.color']='#e2e8f0'
plt.rcParams['axes.labelcolor']='#cbd5e1'; plt.rcParams['xtick.color']='#94a3b8'; plt.rcParams['ytick.color']='#94a3b8'
plt.rcParams['axes.edgecolor']='#334155'; plt.rcParams['grid.color']='#1e293b'
C={'churn':'#f43f5e','retain':'#22d3ee','accent':'#a78bfa','gold':'#fbbf24','green':'#34d399','blue':'#60a5fa'}

df=pd.read_csv('data/telco_segmented.csv')
bundle=joblib.load('models/churn_model.pkl'); model,scaler,feats=bundle['model'],bundle['scaler'],bundle['features']
X=pd.get_dummies(df.drop(columns=[c for c in ['customerID','Churn','ChurnFlag','Cluster','Segment','TenureGroup'] if c in df.columns]),drop_first=True).reindex(columns=feats,fill_value=0)
Xin=scaler.transform(X) if bundle['needs_scaling'] else X
df['ChurnProb']=model.predict_proba(Xin)[:,1]
df['AnnualValue']=df['MonthlyCharges']*12
df['ValueAtRisk']=df['ChurnProb']*df['AnnualValue']
df['RiskBand']=pd.cut(df['ChurnProb'],[0,0.33,0.66,1],labels=['Low','Medium','High'])
df['ValueBand']=pd.cut(df['AnnualValue'],[0,df['AnnualValue'].quantile(.5),df['AnnualValue'].quantile(.8),df['AnnualValue'].max()+1],labels=['Low','Mid','High'])
def action(r):
    if r['RiskBand']=='High' and r['ValueBand']=='High': return 'Urgent Save'
    if r['RiskBand']=='High' and r['ValueBand']=='Mid': return 'Proactive Offer'
    if r['RiskBand']=='High': return 'Automated Winback'
    if r['RiskBand']=='Medium' and r['ValueBand']=='High': return 'VIP Monitor'
    if r['RiskBand']=='Medium': return 'Nurture'
    return 'Maintain'
df['Action']=df.apply(action,axis=1)

fig,ax=plt.subplots(1,2,figsize=(14,5.5))
mat=pd.crosstab(df['ValueBand'],df['RiskBand']).reindex(index=['High','Mid','Low'],columns=['Low','Medium','High'])
sns.heatmap(mat,annot=True,fmt='d',cmap='rocket',linewidths=2,linecolor='#0b1120',annot_kws={'size':13,'weight':'bold'},ax=ax[0])
ax[0].set_title('Action Matrix: Value × Churn Risk',fontsize=13,weight='bold',color='#e2e8f0'); ax[0].set_xlabel('Churn Risk'); ax[0].set_ylabel('Customer Value')
var=df.groupby('Action')['ValueAtRisk'].sum().sort_values()
ax[1].barh(range(len(var)),var.values/1000,color=C['churn'])
ax[1].set_yticks(range(len(var))); ax[1].set_yticklabels(var.index)
ax[1].set_title('Annual Revenue at Risk by Action ($K)',fontsize=13,weight='bold',color='#e2e8f0')
for i,v in enumerate(var.values/1000): ax[1].text(v+1,i,f'${v:.0f}K',va='center',weight='bold',color='#e2e8f0',fontsize=9)
plt.tight_layout(); plt.savefig('outputs/11_action_matrix.png',bbox_inches='tight'); plt.close()
print("✅ 11_action_matrix.png")

t=bundle.get('opt_threshold',0.5); SAVE_RATE=0.30; COST=50
targets=df[df['ChurnProb']>=t]
saved=(targets['ChurnProb']*targets['AnnualValue']*SAVE_RATE).sum(); cost=len(targets)*COST; roi=(saved-cost)/cost*100
fig,ax=plt.subplots(figsize=(8,5))
bars=ax.bar(['Campaign\nCost','Revenue\nSaved','Net\nGain'],[cost/1000,saved/1000,(saved-cost)/1000],color=['#64748b',C['green'],C['blue']],width=0.6)
ax.set_title(f'Retention Campaign ROI: {roi:.0f}%  (at optimal threshold {t:.2f})',fontsize=13,weight='bold',color='#e2e8f0'); ax.set_ylabel('$ thousands')
for b in bars: ax.text(b.get_x()+b.get_width()/2,b.get_height()+3,f'${b.get_height():.0f}K',ha='center',weight='bold',color='#e2e8f0')
plt.tight_layout(); plt.savefig('outputs/12_roi.png',bbox_inches='tight'); plt.close()
print(f"✅ 12_roi.png (ROI {roi:.0f}%, targeting {len(targets)} customers)")
df.to_csv('data/telco_scored.csv',index=False)
