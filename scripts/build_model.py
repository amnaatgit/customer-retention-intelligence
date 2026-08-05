"""Enhanced modeling: GridSearchCV tuning, calibration, profit-optimal threshold, gains/lift."""
import sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8')
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns, joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (roc_auc_score,roc_curve,precision_recall_curve,confusion_matrix,
    classification_report,f1_score,average_precision_score)
from xgboost import XGBClassifier
import warnings; warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi']=120; plt.rcParams['figure.facecolor']='#0b1120'; plt.rcParams['axes.facecolor']='#0f1729'
plt.rcParams['savefig.facecolor']='#0b1120'; plt.rcParams['text.color']='#e2e8f0'
plt.rcParams['axes.labelcolor']='#cbd5e1'; plt.rcParams['xtick.color']='#94a3b8'; plt.rcParams['ytick.color']='#94a3b8'
plt.rcParams['axes.edgecolor']='#334155'; plt.rcParams['grid.color']='#1e293b'
C={'churn':'#f43f5e','retain':'#22d3ee','accent':'#a78bfa','gold':'#fbbf24','green':'#34d399','blue':'#60a5fa'}

df=pd.read_csv('data/telco_segmented.csv')
drop=['customerID','Churn','ChurnFlag','Cluster','Segment','TenureGroup']
drop=[c for c in drop if c in df.columns]
y=df['ChurnFlag']; X=pd.get_dummies(df.drop(columns=drop),drop_first=True)
feat_names=X.columns.tolist()
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
scaler=StandardScaler().fit(Xtr); Xtr_s,Xte_s=scaler.transform(Xtr),scaler.transform(Xte)
spw=(ytr==0).sum()/(ytr==1).sum()
cv=StratifiedKFold(5,shuffle=True,random_state=42)
print(f"{X.shape[1]} features, imbalance {spw:.2f}")

# ── Hyperparameter tuning (GridSearchCV) — all three candidates, so the "best
#    model" comparison is fair and not tilted toward whichever one we bothered
#    to tune ──
print("Tuning Logistic Regression via GridSearchCV...")
grid_lr=GridSearchCV(LogisticRegression(max_iter=2000,class_weight='balanced'),
    {'C':[0.01,0.1,1,10],'penalty':['l2'],'solver':['lbfgs']},
    scoring='average_precision',cv=cv,n_jobs=-1)
grid_lr.fit(Xtr_s,ytr)
print("  Best params:",grid_lr.best_params_,"| CV AP:",round(grid_lr.best_score_,3))

print("Tuning Random Forest via GridSearchCV...")
grid_rf=GridSearchCV(RandomForestClassifier(class_weight='balanced',random_state=42),
    {'n_estimators':[200,300],'max_depth':[6,8,10],'min_samples_leaf':[1,3,5]},
    scoring='average_precision',cv=cv,n_jobs=-1)
grid_rf.fit(Xtr,ytr)
print("  Best params:",grid_rf.best_params_,"| CV AP:",round(grid_rf.best_score_,3))

print("Tuning XGBoost via GridSearchCV...")
grid_xgb=GridSearchCV(XGBClassifier(scale_pos_weight=spw,eval_metric='logloss',random_state=42),
    {'n_estimators':[200,300],'max_depth':[3,4,5],'learning_rate':[0.05,0.1]},
    scoring='average_precision',cv=cv,n_jobs=-1)
grid_xgb.fit(Xtr,ytr)
print("  Best params:",grid_xgb.best_params_,"| CV AP:",round(grid_xgb.best_score_,3))

models={
 'Logistic Regression (tuned)':grid_lr.best_estimator_,
 'Random Forest (tuned)':grid_rf.best_estimator_,
 'XGBoost (tuned)':grid_xgb.best_estimator_,
}
results={}
for name,m in models.items():
    Xv=Xte_s if 'Logistic' in name else Xte
    # grid.best_estimator_ is already refit on the full training fold by GridSearchCV (refit=True default)
    proba=m.predict_proba(Xv)[:,1]; pred=(proba>=0.5).astype(int)
    results[name]={'model':m,'proba':proba,'auc':roc_auc_score(yte,proba),'ap':average_precision_score(yte,proba),'f1':f1_score(yte,pred)}
    print(f"  {name:26s} AUC={results[name]['auc']:.3f} PR-AUC={results[name]['ap']:.3f}")

# ── FIG 6: model comparison ──
fig,ax=plt.subplots(1,3,figsize=(15,4.5))
for i,(mt,ti) in enumerate(zip(['auc','ap','f1'],['ROC-AUC','PR-AUC','F1'])):
    vals=[results[n][mt] for n in models]; bars=ax[i].bar(range(len(models)),vals,color=[C['accent'],C['blue'],C['green']],width=0.6)
    ax[i].set_xticks(range(len(models))); ax[i].set_xticklabels(list(models.keys()),rotation=12,ha='right',fontsize=9)
    ax[i].set_title(ti,fontsize=12,weight='bold',color='#e2e8f0'); ax[i].set_ylim(0,1)
    for b,v in zip(bars,vals): ax[i].text(b.get_x()+b.get_width()/2,v+0.02,f'{v:.3f}',ha='center',weight='bold',color='#e2e8f0')
plt.tight_layout(); plt.savefig('outputs/06_model_comparison.png',bbox_inches='tight'); plt.close()
print("✅ 06_model_comparison.png")

# ── FIG 7: ROC + PR ──
fig,ax=plt.subplots(1,2,figsize=(14,5.5))
cols={'Logistic Regression (tuned)':C['accent'],'Random Forest (tuned)':C['blue'],'XGBoost (tuned)':C['green']}
for name in models:
    fpr,tpr,_=roc_curve(yte,results[name]['proba']); ax[0].plot(fpr,tpr,label=f"{name} ({results[name]['auc']:.3f})",color=cols[name],lw=2.5)
    pr,rc,_=precision_recall_curve(yte,results[name]['proba']); ax[1].plot(rc,pr,label=f"{name} ({results[name]['ap']:.3f})",color=cols[name],lw=2.5)
ax[0].plot([0,1],[0,1],'--',color='#64748b'); ax[0].set_title('ROC Curves',fontsize=13,weight='bold',color='#e2e8f0'); ax[0].set_xlabel('FPR'); ax[0].set_ylabel('TPR')
ax[0].legend(facecolor='#1e293b',edgecolor='#334155',labelcolor='#e2e8f0')
ax[1].axhline(yte.mean(),ls='--',color='#64748b'); ax[1].set_title('Precision-Recall Curves',fontsize=13,weight='bold',color='#e2e8f0'); ax[1].set_xlabel('Recall'); ax[1].set_ylabel('Precision')
ax[1].legend(facecolor='#1e293b',edgecolor='#334155',labelcolor='#e2e8f0')
plt.tight_layout(); plt.savefig('outputs/07_roc_pr_curves.png',bbox_inches='tight'); plt.close()
print("✅ 07_roc_pr_curves.png")

best_name=max(results,key=lambda n:results[n]['ap']); best=results[best_name]
print("🏆 Best:",best_name)

# ── FIG 8: confusion matrix + calibration ──
fig,ax=plt.subplots(1,2,figsize=(13,5.5))
cm=confusion_matrix(yte,(best['proba']>=0.5).astype(int))
sns.heatmap(cm,annot=True,fmt='d',cmap='mako',cbar=False,xticklabels=['Retained','Churned'],yticklabels=['Retained','Churned'],annot_kws={'size':15,'weight':'bold'},ax=ax[0])
ax[0].set_title(f'Confusion Matrix — {best_name}',fontsize=12,weight='bold',color='#e2e8f0'); ax[0].set_xlabel('Predicted'); ax[0].set_ylabel('Actual')
frac_pos,mean_pred=calibration_curve(yte,best['proba'],n_bins=10)
ax[1].plot(mean_pred,frac_pos,'o-',color=C['green'],lw=2,label='Model')
ax[1].plot([0,1],[0,1],'--',color='#64748b',label='Perfect calibration')
ax[1].set_title('Calibration Curve',fontsize=12,weight='bold',color='#e2e8f0'); ax[1].set_xlabel('Mean predicted probability'); ax[1].set_ylabel('Actual fraction')
ax[1].legend(facecolor='#1e293b',edgecolor='#334155',labelcolor='#e2e8f0')
plt.tight_layout(); plt.savefig('outputs/08_confusion_matrix.png',bbox_inches='tight'); plt.close()
print("✅ 08_confusion_matrix.png (+ calibration)")

# ── FIG 16: profit-optimal threshold ──
CLV_SAVE=800; RETAIN_COST=50  # $ saved if we catch a churner, $ cost per contact
thresholds=np.linspace(0.1,0.9,50); profits=[]
for t in thresholds:
    pred=(best['proba']>=t).astype(int)
    tp=((pred==1)&(yte==1)).sum(); fp=((pred==1)&(yte==0)).sum()
    profit=tp*CLV_SAVE*0.3 - (tp+fp)*RETAIN_COST  # 30% save rate on true churners
    profits.append(profit)
opt_t=thresholds[np.argmax(profits)]
fig,ax=plt.subplots(figsize=(11,5))
ax.plot(thresholds,profits,color=C['gold'],lw=2.5)
ax.fill_between(thresholds,profits,alpha=0.15,color=C['gold'])
ax.axvline(opt_t,ls='--',color=C['green'],lw=2)
ax.axvline(0.5,ls=':',color='#64748b')
ax.annotate(f'Profit-optimal\nthreshold = {opt_t:.2f}',(opt_t,max(profits)),textcoords='offset points',xytext=(20,-20),color=C['green'],weight='bold',fontsize=11)
ax.set_title('Business-Optimal Decision Threshold (maximize retention profit)',fontsize=13,weight='bold',color='#e2e8f0')
ax.set_xlabel('Classification Threshold'); ax.set_ylabel('Campaign Profit ($)')
plt.tight_layout(); plt.savefig('outputs/16_threshold_optimization.png',bbox_inches='tight'); plt.close()
print(f"✅ 16_threshold_optimization.png (optimal t={opt_t:.2f} vs default 0.5)")

# ── FIG 17: cumulative gains / lift ──
order=np.argsort(-best['proba']); y_sorted=yte.values[order]
cum_churn=np.cumsum(y_sorted)/y_sorted.sum()
pct=np.arange(1,len(y_sorted)+1)/len(y_sorted)
fig,ax=plt.subplots(1,2,figsize=(14,5))
ax[0].plot(pct*100,cum_churn*100,color=C['green'],lw=2.5,label='Model')
ax[0].plot([0,100],[0,100],'--',color='#64748b',label='Random')
ax[0].set_title('Cumulative Gains Chart',fontsize=13,weight='bold',color='#e2e8f0')
ax[0].set_xlabel('% of customers contacted (by risk)'); ax[0].set_ylabel('% of churners captured')
ax[0].legend(facecolor='#1e293b',edgecolor='#334155',labelcolor='#e2e8f0')
p20=cum_churn[int(0.2*len(cum_churn))]*100
ax[0].annotate(f'Top 20% captures\n{p20:.0f}% of churners',(20,p20),textcoords='offset points',xytext=(20,-30),color=C['gold'],weight='bold')
lift=cum_churn/pct
ax[1].plot(pct*100,lift,color=C['accent'],lw=2.5)
ax[1].axhline(1,ls='--',color='#64748b')
ax[1].set_title('Lift Chart',fontsize=13,weight='bold',color='#e2e8f0')
ax[1].set_xlabel('% of customers contacted'); ax[1].set_ylabel('Lift over random')
plt.tight_layout(); plt.savefig('outputs/17_gains_lift.png',bbox_inches='tight'); plt.close()
print(f"✅ 17_gains_lift.png (top 20% captures {p20:.0f}% of churners)")

joblib.dump({'model':best['model'],'scaler':scaler,'features':feat_names,'name':best_name,
             'needs_scaling':'Logistic' in best_name,'opt_threshold':float(opt_t)},'models/churn_model.pkl')
joblib.dump({'X_test':Xte,'y_test':yte,'best_name':best_name},'models/_test.pkl')
print("✅ saved model (best:",best_name,")")
