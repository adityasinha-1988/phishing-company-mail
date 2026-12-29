"""Stage 6. Threshold chosen WITHOUT test companies: inner company-level CV on training companies' service mail, target FPR 10%. Every model gets the same calibration mail."""
import numpy as np,pandas as pd,torch,os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sentence_transformers import SentenceTransformer
torch.set_num_threads(2);m=pd.read_pickle('results/table5.pkl');L=pd.read_csv('results/labels_claude.csv').set_index('id');lab=m.id.map(L.label);sub=m.id.map(L['sub']).fillna('')
keep=~((lab=='Pakka nahi')|(lab.isna()&m.svc)).values;sv0=np.where(lab.notna(),lab=='Service',m.svc);m=m[keep].reset_index(drop=True);sv=sv0[keep].astype(bool);sub=sub[keep].values
print('service',sv.sum(),'orgs',m.org[sv].nunique(),{k:(sub==k).sum() for k in('verify','notice','welcome')})
w=pd.read_pickle('results/table4.pkl');x=pd.read_pickle('results/table3.pkl');d=pd.read_pickle('results/table.pkl');P=(d.set=='pf').values;pf=d[P].reset_index(drop=True);pot=(w.kind=='pot').values;ps=w.svc.values[pot]
y=pf.y.values;T0=np.where((pf.ai==0).values&(pf.src!='Manual').values)[0];rows=[];hits=[]
for n,mm in(('minilm','sentence-transformers/all-MiniLM-L6-v2'),('bge','BAAI/bge-small-en-v1.5')):
    M=SentenceTransformer(mm,device='cpu');M.max_seq_length=256;E=M.encode(m.t.tolist(),batch_size=64,normalize_embeddings=True,show_progress_bar=False).astype(float);
    Z=np.load(f'results/{n}.npy').astype(float)[P];X=np.load(f'results/{n}3.npy').astype(float);W=np.load(f'results/{n}4.npy');tp=W[~pot];Wp=W[pot];Xo=X[x.genre.isin(['political','mailing list (R-help)','old 2002 other']).values]
    def train(idx,nm,rng):
        t=rng.choice(T0,len(T0));e=[Z[t]]+([tp] if 'templates' in nm else [])+([E[idx]] if 'company' in nm else [])
        return LogisticRegression(C=10,max_iter=3000,class_weight='balanced').fit(np.vstack(e),np.r_[y[t],np.zeros(sum(map(len,e[1:])))])
    for s in range(10):
        rng=np.random.default_rng(s);o=m.org.unique();g=m.org.map(dict(zip(o,rng.permutation(len(o))))).values
        for f,(a,b) in enumerate(GroupKFold(5).split(E,groups=g)):
            for nm in('base','+ templates','+ company mail'):
                q=np.zeros(len(a))
                for i,j in GroupKFold(5).split(a,groups=g[a]):q[j]=train(a[i],nm,rng).predict_proba(E[a[j]])[:,1]
                thr=np.quantile(q[sv[a]],.9);c=train(a,nm,rng);p=c.predict_proba(E[b])[:,1];pp=c.predict_proba(Wp)[:,1]
                rows.append(dict(rep=n,train=nm,seed=s,fpr_service=(p[sv[b]]>thr).mean(),**{'fpr_'+k:(p[sub[b]==k]>thr).mean() for k in('verify','notice','welcome')},**{'raw_'+k:(p[sub[b]==k]>=.5).mean() for k in('verify','notice','welcome')},raw_service=(p[sv[b]]>=.5).mean(),fpr_promo=(p[~sv[b]]>thr).mean(),fpr_other=(c.predict_proba(Xo)[:,1]>thr).mean(),recall_service_phish=(pp[ps]>thr).mean(),recall_all_pot=(pp>thr).mean()))
                hits.append(pd.DataFrame(dict(rep=n,train=nm,org=m.org.values[b][sv[b]],h=p[sv[b]]>thr)))
R=pd.DataFrame(rows);S=R.drop(columns='seed').groupby(['rep','train'],sort=False).mean().round(3);k=R.groupby(['rep','train','seed']).recall_service_phish.mean().groupby(['rep','train']).agg(['min','max']).round(3);S.to_csv('results/stage7.csv');pd.set_option('display.width',200);print(S.to_string());print(k.to_string())
H=pd.concat(hits)
for (r,t),q in H.groupby(['rep','train']):
    c=q.groupby('org').h.agg(['sum','size']);B=np.random.default_rng(0).multinomial(len(c),np.ones(len(c))/len(c),4000);v=(B@c['sum'].values)/(B@c['size'].values);print(r,t,'service FPR 95% CI',np.quantile(v,[.025,.975]).round(3))
for i in m[:0].itertuples():print(i.org,'|',i.subject[:70])
