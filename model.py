import os
import warnings
warnings.filterwarnings("ignore", message="Setting penalty=None.*")
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score,roc_curve,log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from scipy.special import expit
def read(f):
 a=pd.read_csv(f+'.csv',sep=';',decimal=',',index_col=0)
 assert a.index.is_unique and a.M.min()>0
 a.Weekend=a.Weekend.fillna(0)
 a['Wshare']=a.Weekend/a.F
 a['Lshare']=a.LastAmount/a.M
 return a
a,b=read('train'),read('test')
y=a.pop('Event');t=b.pop('Event')
features=list(a)
corr=a.corr();corr.to_csv('correlation.csv')
print(corr.round(2).to_string())
bins={'Wshare':[0,.25,.5,.75],'Lshare':[.1,.25,.5,.75,.99999999]}
xs=[];blocks={};stats=[]
for f in features:
 if f not in bins:
  tree=DecisionTreeClassifier(max_leaf_nodes=7,min_samples_leaf=.03,criterion='entropy',random_state=42).fit(a[[f]],y)
  bins[f]=sorted(tree.tree_.threshold[tree.tree_.children_left!=-1])
 cuts=bins[f]
 ix=np.searchsorted(cuts,pd.concat([a[f],b[f]]))
 n=np.bincount(ix[:len(y)]);pos=np.bincount(ix[:len(y)],weights=y)
 neg=n-pos;u=neg/neg.sum();v=pos/pos.sum();w=np.log(u/v)
 ref=n.argmax();blocks[f]=[]
 for j in range(len(n)):
  stats.append([f,j,([-np.inf]+cuts)[j],(cuts+[np.inf])[j],int(j==ref),n[j],pos[j],pos[j]/n[j],w[j],(u[j]-v[j])*w[j]])
  if j!=ref:blocks[f].append(len(xs));xs.append(ix==j)
s=pd.DataFrame(stats,columns='field bin lower_excl upper_incl ref n returns rate woe iv'.split())
s.to_csv('bins.csv',index=False)
print(s.groupby('field').iv.sum());print(s[s.field.isin(['R','Wshare','Lshare','ActiveWeeks'])].round(4).to_string(index=False))
X=np.array(xs,dtype=float).T.copy();A=X[:len(y)];B=X[len(y):]
def cols(fs):return sum([blocks[f] for f in fs],[])
def fit(fs,kind=None):
 c=cols(fs)
 if not c:return None, -2*len(y)*(-log_loss(y,np.full(len(y),y.mean())))+np.log(len(y))
 kw=dict(C=np.inf,solver='lbfgs') if not kind else dict(C=.1,solver='liblinear',l1_ratio=float(kind=='Lasso'),random_state=42)
 m=LogisticRegression(**kw,tol=1e-7,max_iter=1000).fit(A[:,c],y)
 return m,2*log_loss(y,m.predict_proba(A[:,c])[:,1],normalize=False)+(len(c)+1)*np.log(len(y))
fs=[];best=fit(fs)[1];trace=[]
while True:
 options=[]
 for f in features:
  h=[k for k in fs if k!=f] if f in fs else fs+[f]
  options.append((fit(h)[1],h))
 val,h=min(options)
 if val>=best:break
 fs=h;best=val;trace.append((val,','.join(fs)))
print(trace);pd.DataFrame(trace,columns=['BIC','factors']).to_csv('steps.csv',index=False)
out=pd.DataFrame({'actual':t});metrics=[];coeff=[]
fig,ax=plt.subplots(figsize=(7,3.4))
for name,h in [('R',['R']),('Stepwise',fs),('Lasso',features),('Ridge',features)]:
 m,_=fit(h,name if name in ['Lasso','Ridge'] else None)
 c=cols(h);p=m.predict_proba(B[:,c])[:,1];out[name]=p
 assert np.allclose(expit(B[:,c]@m.coef_[0]+m.intercept_[0]),p)
 auc=roc_auc_score(t,p);metrics.append([name,roc_auc_score(y,m.predict_proba(A[:,c])[:,1]),auc,auc-metrics[0][2] if metrics else 0])
 xx,yy,_=roc_curve(t,p);ax.plot(xx,yy,label=f'{name}  {auc:.5f}',ls=['-', '-', '--',':'][len(metrics)-1])
 coeff.append([name,'intercept',-1,m.intercept_[0]])
 for f in h:
  for j,k in zip(s[(s.field==f)&(s.ref==0)].bin,blocks[f]):coeff.append([name,f,j,m.coef_[0][c.index(k)]])
ax.plot([0,1],[0,1],color='gray',ls='--');ax.set(xlabel='Доля ложноположительных решений',ylabel='Доля выявленных возвратов');ax.legend();fig.tight_layout();fig.savefig('roc.png',dpi=190)
pd.DataFrame(metrics,columns=['model','train_auc','test_auc','delta']).to_csv('metrics.csv',index=False);print(metrics)
co=pd.DataFrame(coeff,columns=['model','field','bin','beta']);co['OR']=np.exp(co.beta);co.to_csv('coefficients.csv',index=False)
print(co[(co.model=='Stepwise')&co.field.isin(['R','F','ActiveWeeks'])])
out.sort_values('Stepwise',ascending=False).to_csv('scores.csv',sep=';',decimal=',',float_format='%.9f')
