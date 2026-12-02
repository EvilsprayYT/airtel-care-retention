import os,json,time
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
from sklearn.base import clone
from imblearn.over_sampling import SMOTE
os.makedirs('outputs',exist_ok=True)
df=pd.read_csv('outputs/subscriber_features.csv',keep_default_na=True); y=df.churned.astype(int)
num=['tenure_months','monthly_charges_inr','support_calls_30d','autopay','tickets_90d','avg_resolution_hours','high_priority_tickets','usage_change_pct','usage_3m_avg_gb']; cats=['line','contract']; cand=num+cats
X=pd.get_dummies(df[cand].copy(),columns=cats,drop_first=True).astype(float); X[['tickets_90d','high_priority_tickets']]=X[['tickets_90d','high_priority_tickets']].fillna(0)
Xtr,Xte,ytr,yte,itr,ite=train_test_split(X,y,np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
base=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000,random_state=42)); base.fit(Xtr,ytr); prob=base.predict_proba(Xte)[:,1]
sm=SMOTE(random_state=42); Xsm,ysm=sm.fit_resample(make_pipeline(SimpleImputer(strategy='median'),StandardScaler()).fit_transform(Xtr),ytr)
json.dump({'train_rows':len(Xtr),'test_rows':len(Xte),'train_churners':int(ytr.sum()),'test_churners':int(yte.sum()),'lazy_accuracy':float((yte==0).mean()),'lazy_recall':0,'smote_train_rows':len(Xsm),'smote_train_churners':int(ysm.sum())},open('outputs/split_and_baseline.json','w'),indent=2)
# leakage scan
scan=[]
for f in num+['retention_offer_declined','cancellation_reason']:
 a=df[f].notna().astype(int).to_numpy() if f=='cancellation_reason' else (X[f].fillna(X[f].median()).to_numpy() if f in X.columns else pd.to_numeric(df[f],errors='coerce').fillna(df[f].median()).to_numpy())
 auc=roc_auc_score(y,a); auc=max(auc,1-auc); scan.append([f,auc,auc>=.90])
pd.DataFrame(scan,columns=['feature','single_feature_auc','flagged']).to_csv('outputs/leakage_scan.csv',index=False)
# compare logistic with and without leakage columns
leakX=df[['retention_offer_declined']].copy(); leakX['cancellation_reason']=df.cancellation_reason.notna().astype(int); leakX=pd.concat([X.reset_index(drop=True),leakX],axis=1).astype(float)
leak_rows=[]
for label,xx in [('clean',X),('with_leaks',leakX)]:
 a,b,c,e=train_test_split(xx,y,test_size=.2,random_state=42,stratify=y); m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000,random_state=42)); m.fit(a,c); co=m[-1].coef_[0]; absco=np.abs(co); leak_rows.append([label,roc_auc_score(e,m.predict_proba(b)[:,1]),absco.max(),np.median(np.delete(absco,absco.argmax()))])
pd.DataFrame(leak_rows,columns=['variant','test_auc','largest_abs_coefficient','median_abs_other_coefficients']).to_csv('outputs/leakage_model_comparison.csv',index=False)
models=[('lr',LogisticRegression(max_iter=1000,random_state=42)),('knn_k3',KNeighborsClassifier(n_neighbors=3)),('knn_k5',KNeighborsClassifier(n_neighbors=5)),('knn_k7',KNeighborsClassifier(n_neighbors=7)),('knn_k9',KNeighborsClassifier(n_neighbors=9)),('knn_k11',KNeighborsClassifier(n_neighbors=11)),('knn_k7_manhattan',KNeighborsClassifier(n_neighbors=7,p=1)),('dt_entropy',DecisionTreeClassifier(criterion='entropy',random_state=42)),('dt_gini',DecisionTreeClassifier(criterion='gini',random_state=42)),('dt_entropy_d4',DecisionTreeClassifier(criterion='entropy',max_depth=4,random_state=42)),('rf_10',RandomForestClassifier(n_estimators=10,random_state=42)),('rf_20',RandomForestClassifier(n_estimators=20,random_state=42)),('rf_50',RandomForestClassifier(n_estimators=50,random_state=42)),('rf_100',RandomForestClassifier(n_estimators=100,random_state=42)),('gb_lr0.1',GradientBoostingClassifier(learning_rate=.1,max_depth=3,n_estimators=100,random_state=42)),('gb_lr0.5',GradientBoostingClassifier(learning_rate=.5,max_depth=3,n_estimators=100,random_state=42))]
cv=StratifiedKFold(5,shuffle=True,random_state=42); model_rows=[]
for name,model in models:
 pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),model); st=time.perf_counter(); z=cross_validate(pipe,Xtr,ytr,cv=cv,scoring={'f1':'f1','auc':'roc_auc','accuracy':'accuracy'},return_train_score=True,n_jobs=1); elapsed=(time.perf_counter()-st)/5; auc=z['test_auc'].mean(); ast=z['test_auc'].std(ddof=1); model_rows.append([name,z['test_f1'].mean(),z['test_f1'].std(ddof=1),auc,ast,auc-2*ast,auc+2*ast,z['test_accuracy'].mean(),z['train_accuracy'].mean(),elapsed])
pd.DataFrame(model_rows,columns=['model','cv_f1_mean','cv_f1_std','cv_auc_mean','cv_auc_std','cv_auc_low','cv_auc_high','cv_accuracy_mean','train_accuracy_mean','fit_seconds_mean']).to_csv('outputs/model_comparison.csv',index=False)
# imbalance approaches
imb=[]
for name,mod in [('none',LogisticRegression(max_iter=1000,random_state=42)),('class_weight_balanced',LogisticRegression(max_iter=1000,random_state=42,class_weight='balanced'))]:
 pp=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),mod); pp.fit(Xtr,ytr); pr=pp.predict_proba(Xte)[:,1]; pred=(pr>=.5).astype(int); imb.append([name,accuracy_score(yte,pred),precision_score(yte,pred,zero_division=0),recall_score(yte,pred),f1_score(yte,pred),roc_auc_score(yte,pr)])
prep=make_pipeline(SimpleImputer(strategy='median'),StandardScaler()); a=prep.fit_transform(Xtr); b=prep.transform(Xte); aa,yy=SMOTE(random_state=42).fit_resample(a,ytr); smod=LogisticRegression(max_iter=1000,random_state=42).fit(aa,yy); pr=smod.predict_proba(b)[:,1]; pred=(pr>=.5).astype(int); imb.append(['smote',accuracy_score(yte,pred),precision_score(yte,pred,zero_division=0),recall_score(yte,pred),f1_score(yte,pred),roc_auc_score(yte,pr)])
pd.DataFrame(imb,columns=['strategy','accuracy','precision','recall','f1','roc_auc']).to_csv('outputs/imbalance_comparison.csv',index=False)
# threshold grid
rows=[]
for th in np.arange(.10,.701,.05):
 pred=prob>=round(th,2); tp=int(((pred==1)&(yte==1)).sum()); fp=int(((pred==1)&(yte==0)).sum()); fn=int(((pred==0)&(yte==1)).sum()); prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0; f=2*prec*rec/(prec+rec) if prec+rec else 0; net=tp*.35*4800-(tp+fp)*500; rows.append([round(th,2),tp,fp,fn,prec,rec,f,net])
thdf=pd.DataFrame(rows,columns=['threshold','tp','fp','fn','precision','recall','f1','net_value_inr']); thdf.to_csv('outputs/threshold_table.csv',index=False); thdf[['threshold','tp','fp','net_value_inr']].assign(net_value_cost_1000=lambda z:z.tp*.35*4800-(z.tp+z.fp)*1000).to_csv('outputs/double_cost_sensitivity.csv',index=False); best=thdf.loc[thdf.net_value_inr.idxmax()]; fbest=thdf.loc[thdf.f1.idxmax()]
json.dump({'threshold':float(best.threshold),'net_value_inr':float(best.net_value_inr),'f1_optimal_threshold':float(fbest.threshold),'net_value_at_f1_optimal_inr':float(fbest.net_value_inr)},open('outputs/chosen_threshold.json','w'),indent=2)
# coefficients
coef=base[-1].coef_[0]; pd.DataFrame({'feature':X.columns,'coefficient':coef}).to_csv('outputs/lr_coefficients.csv',index=False)
# OOF probabilities on full data
pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000,random_state=42)); oof=cross_val_predict(pipe,X,y,cv=StratifiedKFold(5,shuffle=True,random_state=42),method='predict_proba')[:,1]; T=float(best.threshold); bands=np.where(oof>=T,'High',np.where(oof>=T/2,'Medium','Low'))
pd.DataFrame({'subscriber_id':df.subscriber_id,'churn_probability':np.round(oof,4),'risk_band':bands}).to_csv('outputs/churn_scores.csv',index=False)
summary={'oof_roc_auc':float(roc_auc_score(y,oof)),'threshold':T,'rows_per_band':{},'churn_rate_per_band':{}}
for band in ['High','Medium','Low']:
 mask=bands==band; summary['rows_per_band'][band]=int(mask.sum()); summary['churn_rate_per_band'][band]=float(y[mask].mean()) if mask.any() else 0
json.dump(summary,open('outputs/churn_scores_summary.json','w'),indent=2)
if __name__=='__main__': pass
