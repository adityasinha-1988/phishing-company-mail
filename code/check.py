"""Does the 70% false alarm on 2024+ manual legit mail come from manual PHISHING left in training?"""
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
d=pd.read_pickle('results/table.pkl');P=(d.set=='pf').values;pf=d[P].reset_index(drop=True);man=(pf.src=='Manual').values
x=pd.read_pickle('results/table3.pkl');fit=lambda Z,y:LogisticRegression(C=10,max_iter=3000,class_weight='balanced').fit(Z,y)
hu=(pf.ai==0).values;y=pf.y.values;rows=[]
for rep in('minilm','bge'):
    Z=np.load(f'results/{rep}.npy').astype(float)[P];X=np.load(f'results/{rep}3.npy').astype(float)
    lm=np.where(man&(y==0))[0];pm=np.where(man&(y==1))[0]
    for ai in(0,1):
      for nm,T in {'manual phishing IN training (as before)':hu&~(man&(y==0)),'no manual mail at all in training':hu&~man}.items():
        T=np.where(T)[0]
        if ai:
            ids=set(pf.sid[T][y[T]==1]);T=np.r_[T,pf[(pf.ai==1)&(pf.y==1)&pf.sid.isin(ids)].groupby('sid').sample(1,random_state=0).index]
        r=dict(rep=rep,aiphish=ai,train=nm)
        ps=[];pp=[]
        for s in range(10):
            t=np.random.default_rng(s).choice(T,len(T));m=fit(Z[t],y[t]);ps.append(m.predict_proba(Z)[:,1]);pp.append(m.predict_proba(X)[:,1])
        p=np.array(ps)>=.5;q=np.array(pp)>=.5;f=lambda c:p[:,c].mean().round(3)
        r['legit manual human']=f(man&(y==0)&hu);r['legit manual AI']=f(man&(y==0)&~hu);r['auc manual hum']=round(np.mean([auc(y[man&hu],a[man&hu]) for a in ps]),3)
        r['auc manual AI']=round(np.mean([auc(y[man&~hu],a[man&~hu]) for a in ps]),3)
        for g in('newsletter','political','mailing list (R-help)','old 2007 account/transaction'):r[g[:14]]=q[:,(x.genre==g).values].mean().round(3)
        if 'no manual' in nm:r['rec manual phish hum']=f(man&(y==1)&hu)
        rows.append(r)
R=pd.DataFrame(rows);R.to_csv('results/check.csv',index=False);pd.set_option('display.width',250);print(R.to_string())
