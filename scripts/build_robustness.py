"""Statistical robustness check for the champion model.

Two things a single 75/25 holdout split can't tell you:
  1. How much does performance vary across different data splits? (CV mean +/- std)
  2. Does the imbalance-handling approach actually matter? scale_pos_weight (used in
     build_model.py) vs SMOTE oversampling (imbalanced-learn is a listed dependency
     but was never actually exercised anywhere in the codebase — this fixes that).

SMOTE is fit inside each training fold only, never on the held-out fold, so there's
no resampling leakage into the reported scores.
"""
import sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8')
import pandas as pd, numpy as np, joblib, matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import warnings; warnings.filterwarnings('ignore')

plt.rcParams['figure.dpi']=120; plt.rcParams['figure.facecolor']='#0b1120'; plt.rcParams['axes.facecolor']='#0f1729'
plt.rcParams['savefig.facecolor']='#0b1120'; plt.rcParams['text.color']='#e2e8f0'
plt.rcParams['axes.labelcolor']='#cbd5e1'; plt.rcParams['xtick.color']='#94a3b8'; plt.rcParams['ytick.color']='#94a3b8'
plt.rcParams['axes.edgecolor']='#334155'; plt.rcParams['grid.color']='#1e293b'
C={'accent':'#a78bfa','green':'#34d399','gold':'#fbbf24'}

df=pd.read_csv('data/telco_segmented.csv')
drop=['customerID','Churn','ChurnFlag','Cluster','Segment','TenureGroup']
drop=[c for c in drop if c in df.columns]
y=df['ChurnFlag']; X=pd.get_dummies(df.drop(columns=drop),drop_first=True)

bundle=joblib.load('models/churn_model.pkl')
assert bundle['features']==X.columns.tolist(), "feature mismatch vs saved model"

# reuse the already-tuned hyperparameters instead of re-running GridSearchCV
best_params={k:v for k,v in bundle['model'].get_params().items()
             if k not in ('scale_pos_weight','random_state')}

cv=StratifiedKFold(5,shuffle=True,random_state=42)
strategies={'scale_pos_weight (current)':'spw','SMOTE oversampling':'smote'}
rows=[]
for label,mode in strategies.items():
    aucs,aps=[],[]
    for tr_idx,va_idx in cv.split(X,y):
        Xtr,Xva=X.iloc[tr_idx],X.iloc[va_idx]; ytr,yva=y.iloc[tr_idx],y.iloc[va_idx]
        if mode=='spw':
            spw=(ytr==0).sum()/(ytr==1).sum()
            m=XGBClassifier(**best_params,scale_pos_weight=spw,random_state=42)
            m.fit(Xtr,ytr)
        else:
            Xtr_r,ytr_r=SMOTE(random_state=42).fit_resample(Xtr,ytr)
            m=XGBClassifier(**best_params,random_state=42)
            m.fit(Xtr_r,ytr_r)
        proba=m.predict_proba(Xva)[:,1]
        aucs.append(roc_auc_score(yva,proba)); aps.append(average_precision_score(yva,proba))
    rows.append({'strategy':label,'roc_auc_mean':np.mean(aucs),'roc_auc_std':np.std(aucs),
                 'pr_auc_mean':np.mean(aps),'pr_auc_std':np.std(aps)})
    print(f"  {label:28s} ROC-AUC={np.mean(aucs):.3f}±{np.std(aucs):.3f}  PR-AUC={np.mean(aps):.3f}±{np.std(aps):.3f}")

res=pd.DataFrame(rows)
res.to_csv('outputs/cv_robustness.csv',index=False)

fig,ax=plt.subplots(1,2,figsize=(12,4.5))
for i,(metric,title) in enumerate([('roc_auc','ROC-AUC'),('pr_auc','PR-AUC')]):
    means=res[f'{metric}_mean']; stds=res[f'{metric}_std']
    bars=ax[i].bar(res['strategy'],means,yerr=stds,capsize=6,color=[C['accent'],C['green']],width=0.55)
    ax[i].set_title(f'5-Fold CV {title} (mean ± std)',fontsize=12,weight='bold',color='#e2e8f0')
    ax[i].set_xticklabels(res['strategy'],rotation=10,ha='right',fontsize=9)
    ax[i].set_ylim(0,1)
    for b,v in zip(bars,means): ax[i].text(b.get_x()+b.get_width()/2,v+0.03,f'{v:.3f}',ha='center',weight='bold',color='#e2e8f0')
plt.tight_layout(); plt.savefig('outputs/19_cv_robustness.png',bbox_inches='tight'); plt.close()
print("✅ 19_cv_robustness.png + outputs/cv_robustness.csv")

winner=res.loc[res['pr_auc_mean'].idxmax(),'strategy']
print(f"\nConclusion: '{winner}' has the higher mean PR-AUC across 5 folds — "
      f"{'confirms' if winner.startswith('scale') else 'contradicts'} the choice made in build_model.py.")
