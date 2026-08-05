import sys, io
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8')
import pandas as pd, numpy as np, matplotlib.pyplot as plt, joblib, shap
import warnings; warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi']=120; plt.rcParams['figure.facecolor']='#0b1120'; plt.rcParams['savefig.facecolor']='#0b1120'
bundle=joblib.load('models/churn_model.pkl'); test=joblib.load('models/_test.pkl')
model=bundle['model']; X_test=test['X_test']
expl=shap.TreeExplainer(model); sv=expl.shap_values(X_test)
sv_churn=sv[1] if isinstance(sv,list) else (sv[:,:,1] if sv.ndim==3 else sv)

plt.figure(figsize=(9,7))
shap.summary_plot(sv_churn,X_test,max_display=12,show=False)
plt.title('SHAP: What Drives Churn',fontsize=13,weight='bold')
plt.tight_layout(); plt.savefig('outputs/09_shap_summary.png',bbox_inches='tight',facecolor='white'); plt.close()
print("✅ 09_shap_summary.png")

plt.figure(figsize=(9,6))
shap.summary_plot(sv_churn,X_test,plot_type='bar',max_display=12,show=False,color='#a78bfa')
plt.title('Top Churn Drivers (mean |SHAP|)',fontsize=13,weight='bold')
plt.tight_layout(); plt.savefig('outputs/10_shap_importance.png',bbox_inches='tight',facecolor='white'); plt.close()
print("✅ 10_shap_importance.png")

# dependence plot for top feature
top_feat=X_test.columns[np.argsort(-np.abs(sv_churn).mean(0))[0]]
plt.figure(figsize=(9,6))
shap.dependence_plot(top_feat,sv_churn,X_test,show=False)
plt.title(f'SHAP Dependence: {top_feat}',fontsize=13,weight='bold')
plt.tight_layout(); plt.savefig('outputs/18_shap_dependence.png',bbox_inches='tight',facecolor='white'); plt.close()
print(f"✅ 18_shap_dependence.png ({top_feat})")
joblib.dump({'expected_value':expl.expected_value[1] if isinstance(expl.expected_value,(list,np.ndarray)) else expl.expected_value},'models/shap_meta.pkl')
