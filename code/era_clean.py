"""Year trend with genre fixed; training contains no mail from the Manual source."""
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr
d=pd.read_pickle('results/table.pkl');P=(d.set=='pf').values;pf=d[P].reset_index(drop=True);x=pd.read_pickle('results/table3.pkl');y=pf.y.values;T0=np.where((pf.ai==0).values&(pf.src!='Manual').values)[0]
for n in('minilm','bge'):
    Z=np.load(f'results/{n}.npy').astype(float)[P];X=np.load(f'results/{n}3.npy').astype(float);p=np.zeros(len(X))
    for s in range(10):
        t=np.random.default_rng(s).choice(T0,len(T0));p+=LogisticRegression(C=10,max_iter=3000,class_weight='balanced').fit(Z[t],y[t]).predict_proba(X)[:,1]/10
    x[n]=100*(p>=.5);x[n+'_p']=p
g=x[x.genre.isin(['mailing list (R-help)','newsletter','political','old 2002 account/transaction','old 2007 account/transaction','old 2007 other'])]
t=g.groupby(['genre','per']).agg(n=('minilm','size'),minilm=('minilm','mean'),bge=('bge','mean')).round(1);t.to_csv('results/era_clean.csv');print(t.to_string())
for k in('mailing list (R-help)','newsletter'):
    q=x[x.genre==k];print(k,[(n,[round(float(v),3) for v in spearmanr(q.year.astype(float),q[n+'_p'])]) for n in('minilm','bge')])
