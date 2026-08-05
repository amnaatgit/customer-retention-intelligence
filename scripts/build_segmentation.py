"""Enhanced segmentation: engineered features + K-Means + rich profiling."""
import sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8')
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from mpl_toolkits.mplot3d import Axes3D
import warnings; warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi']=120; plt.rcParams['figure.facecolor']='#0b1120'; plt.rcParams['axes.facecolor']='#0f1729'
plt.rcParams['savefig.facecolor']='#0b1120'; plt.rcParams['text.color']='#e2e8f0'
plt.rcParams['axes.labelcolor']='#cbd5e1'; plt.rcParams['xtick.color']='#94a3b8'; plt.rcParams['ytick.color']='#94a3b8'
plt.rcParams['axes.edgecolor']='#334155'; plt.rcParams['grid.color']='#1e293b'

df=pd.read_csv('data/telco_clean.csv')

# ── Enhanced feature engineering ──
svc_cols=['PhoneService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
df['NumServices']=df[svc_cols].apply(lambda r: sum(v=='Yes' for v in r),axis=1)
df['AvgMonthlySpend']=df['MonthlyCharges']
df['SpendPerService']=df['MonthlyCharges']/(df['NumServices']+1)
df['TenureYears']=df['tenure']/12
df['CLV']=df['MonthlyCharges']*df['tenure']  # realized lifetime value

rfm=pd.DataFrame({'Recency':df['tenure'].max()-df['tenure'],'Frequency':df['NumServices'],'Monetary':df['TotalCharges']})
X=StandardScaler().fit_transform(rfm)

# ── Cluster selection ──
ks=range(2,9); inertias=[]; sils=[]
for k in ks:
    km=KMeans(n_clusters=k,random_state=42,n_init=10).fit(X)
    inertias.append(km.inertia_); sils.append(silhouette_score(X,km.labels_))
fig,ax=plt.subplots(1,2,figsize=(14,4.5))
ax[0].plot(list(ks),inertias,'o-',color='#a78bfa',lw=2.5,ms=9); ax[0].axvline(4,ls='--',color='#f43f5e',alpha=0.6)
ax[0].set_title('Elbow Method',fontsize=13,weight='bold',color='#e2e8f0'); ax[0].set_xlabel('k'); ax[0].set_ylabel('Inertia')
ax[1].plot(list(ks),sils,'o-',color='#22d3ee',lw=2.5,ms=9); ax[1].axvline(4,ls='--',color='#f43f5e',alpha=0.6)
ax[1].set_title('Silhouette Score',fontsize=13,weight='bold',color='#e2e8f0'); ax[1].set_xlabel('k'); ax[1].set_ylabel('Score')
plt.tight_layout(); plt.savefig('outputs/04_cluster_selection.png',bbox_inches='tight'); plt.close()
print("✅ 04_cluster_selection.png")

K=4
km=KMeans(n_clusters=K,random_state=42,n_init=10).fit(X)
df['Cluster']=km.labels_; rfm['Cluster']=km.labels_
prof=rfm.groupby('Cluster').agg(Recency=('Recency','mean'),Frequency=('Frequency','mean'),Monetary=('Monetary','mean'),Size=('Recency','size')).round(1)
prof['ChurnRate']=df.groupby('Cluster')['ChurnFlag'].mean().values*100
def name_seg(r):
    if r['Monetary']>prof['Monetary'].median() and r['ChurnRate']<prof['ChurnRate'].median(): return 'Champions'
    if r['Monetary']>prof['Monetary'].median(): return 'At-Risk High-Value'
    if r['ChurnRate']>prof['ChurnRate'].median(): return 'Vulnerable New'
    return 'Steady Low-Value'
prof['Segment']=prof.apply(name_seg,axis=1)
df['Segment']=df['Cluster'].map(prof['Segment'].to_dict())
SEG_C={'Champions':'#34d399','At-Risk High-Value':'#f43f5e','Vulnerable New':'#fbbf24','Steady Low-Value':'#60a5fa'}

# ── FIG 5: 4-panel rich segment profile ──
fig=plt.figure(figsize=(16,10)); gs=fig.add_gridspec(2,2,hspace=0.3,wspace=0.25)
# 3D scatter
ax=fig.add_subplot(gs[0,0],projection='3d')
for seg in df['Segment'].unique():
    d=df[df['Segment']==seg]
    ax.scatter(d['tenure'],d['NumServices'],d['TotalCharges'],s=10,alpha=0.5,label=seg,color=SEG_C[seg])
ax.set_xlabel('Tenure'); ax.set_ylabel('Services'); ax.set_zlabel('Total $')
ax.set_title('RFM Segments (3D)',fontsize=13,weight='bold',color='#e2e8f0')
ax.legend(fontsize=7,facecolor='#1e293b',edgecolor='#334155',labelcolor='#e2e8f0')
ax.xaxis.pane.set_facecolor('#0f1729'); ax.yaxis.pane.set_facecolor('#0f1729'); ax.zaxis.pane.set_facecolor('#0f1729')
# sizes
ax=fig.add_subplot(gs[0,1])
sz=df['Segment'].value_counts()
bars=ax.bar(range(len(sz)),sz.values,color=[SEG_C[s] for s in sz.index],width=0.65)
ax.set_xticks(range(len(sz))); ax.set_xticklabels(sz.index,rotation=15,ha='right',fontsize=9)
ax.set_title('Customers per Segment',fontsize=13,weight='bold',color='#e2e8f0')
for i,v in enumerate(sz.values): ax.text(i,v+30,f'{v}\n({v/len(df)*100:.0f}%)',ha='center',weight='bold',color='#e2e8f0',fontsize=9)
# churn rate
ax=fig.add_subplot(gs[1,0])
cr=(df.groupby('Segment')['ChurnFlag'].mean()*100).reindex(sz.index)
bars=ax.bar(range(len(cr)),cr.values,color=[SEG_C[s] for s in cr.index],width=0.65)
ax.set_xticks(range(len(cr))); ax.set_xticklabels(cr.index,rotation=15,ha='right',fontsize=9)
ax.set_title('Churn Rate per Segment',fontsize=13,weight='bold',color='#e2e8f0'); ax.set_ylabel('Churn %')
for i,v in enumerate(cr.values): ax.text(i,v+0.8,f'{v:.0f}%',ha='center',weight='bold',color='#e2e8f0')
# value contribution
ax=fig.add_subplot(gs[1,1])
val=df.groupby('Segment')['CLV'].sum().reindex(sz.index)
bars=ax.bar(range(len(val)),val.values/1000,color=[SEG_C[s] for s in val.index],width=0.65)
ax.set_xticks(range(len(val))); ax.set_xticklabels(val.index,rotation=15,ha='right',fontsize=9)
ax.set_title('Total Lifetime Value per Segment ($K)',fontsize=13,weight='bold',color='#e2e8f0')
for i,v in enumerate(val.values/1000): ax.text(i,v+20,f'${v:.0f}K',ha='center',weight='bold',color='#e2e8f0',fontsize=9)
plt.savefig('outputs/05_segments.png',bbox_inches='tight'); plt.close()
print("✅ 05_segments.png (4-panel rich profile)")

df.to_csv('data/telco_segmented.csv',index=False)
prof.to_csv('outputs/segment_profile.csv')
print("✅ segmentation complete:",dict(zip(prof['Segment'],prof['Size'])))
