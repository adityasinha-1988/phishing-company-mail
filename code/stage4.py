"""Stage 4. Genre coverage: does adding service templates to the legit class fix real service mail? Tests: held-out template products, one real inbox (Manual legit), Phishing Pot."""
import re,numpy as np,pandas as pd,torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
src=open('code/build3.py').read();exec(re.search(r'def clean.*?\n    return[^\n]*',src,re.S).group(0).join(['import html\n','']));exec(re.search(r"^K=.*$",src,re.M).group(0));exec(re.search(r"^EN=.*$",src,re.M).group(0))
svc=lambda s:s.str.lower().str.findall(K).map(lambda l:len(set(l))).values>=1
d=pd.read_pickle('results/table.pkl');P=(d.set=='pf').values;pf=d[P].reset_index(drop=True);man=(pf.src=='Manual').values;hu=(pf.ai==0).values;y=pf.y.values
t=pd.read_pickle('data/tpl/templates.pkl');t=pd.DataFrame(dict(g=t.g,kind='tpl',t=[clean('',b).lstrip('. ') for b in t.body]))
q=pd.read_pickle('data/tpl/pot.pkl');q=q.sample(min(2000,len(q)),random_state=0);q=pd.DataFrame(dict(g='pot',kind='pot',t=[clean('',b).lstrip('. ') for b in q.body]))  # bodies only: templates have no subject
mm=pf[man&(y==0)&hu];w=pd.concat([t,q],ignore_index=True);w=w[w.t.str.split().str.len()>=10].reset_index(drop=True);w['svc']=svc(w.t);w.to_pickle('results/table4.pkl');print(w.groupby(['kind','svc']).size())
x=pd.read_pickle('results/table3.pkl');enm=pf.t.map(en).values;print('manual legit english',(man&(y==0)&hu&enm).sum())
from sentence_transformers import SentenceTransformer
torch.set_num_threads(2);rows=[]
for rep,m in(('minilm','sentence-transformers/all-MiniLM-L6-v2'),('bge','BAAI/bge-small-en-v1.5')):
    M=SentenceTransformer(m,device='cpu');M.max_seq_length=256;W=M.encode(w.t.tolist(),batch_size=64,normalize_embeddings=True,show_progress_bar=False).astype(float);np.save(f'results/{rep}4.npy',W)
    Z=np.load(f'results/{rep}.npy').astype(float)[P];X=np.load(f'results/{rep}3.npy').astype(float)
    T0=np.where(hu&~man)[0];ti=np.where(w.kind=='tpl')[0];pi=np.where(w.kind=='pot')[0];ps=pi[w.svc.values[pi]]
    nl=np.where(x.genre=='newsletter')[0];oth=np.where(x.genre.isin(['political','mailing list (R-help)','old 2002 other']))[0];av=np.where((pf.ai==1)&(y==0)&~man)[0];mh=man&(y==0)&hu&enm;ma=man&(y==0)&~hu&enm
    for s in range(5):
        rng=np.random.default_rng(s);gs=w.g.values[ti];perm={g:i for i,g in enumerate(rng.permutation(np.unique(gs)))}
        for f,(a,b) in enumerate(GroupKFold(5).split(ti,groups=[perm[g] for g in gs])):
            n=len(a);boot=rng.choice(T0,len(T0))
            for nm,(E,lab) in {'base (old benchmark)':(None,0),'+ templates':(W[ti[a]],0),'+ same no. newsletters':(X[rng.choice(nl,n)],0),'+ same no. AI legit':(Z[rng.choice(av,n)],0)}.items():
                A=Z[boot] if E is None else np.r_[Z[boot],E];yy=y[boot] if E is None else np.r_[y[boot],np.zeros(n)]
                c=LogisticRegression(C=10,max_iter=3000,class_weight='balanced').fit(A,yy);g=lambda V:c.predict_proba(V)[:,1]
                pt,pp,pps,pm,pa,po=g(W[ti[b]]),g(W[pi]),g(W[ps]),g(Z[mh]),g(Z[ma]),g(X[oth]);u=lambda l,h:auc(np.r_[np.zeros(len(l)),np.ones(len(h))],np.r_[l,h])
                rows.append(dict(rep=rep,train=nm,fpr_tpl_heldout=(pt>=.5).mean(),fpr_inbox=(pm>=.5).mean(),fpr_inbox_AI=(pa>=.5).mean(),fpr_other=(po>=.5).mean(),rec_pot=(pp>=.5).mean(),rec_pot_svc=(pps>=.5).mean(),auc_tpl_v_potsvc=u(pt,pps),auc_inbox_v_potsvc=u(pm,pps),auc_other_v_pot=u(po,pp)))
R=pd.DataFrame(rows);R.to_csv('results/stage4_folds.csv',index=False);S=R.groupby(['rep','train'],sort=False).mean().round(3);S.to_csv('results/stage4_summary.csv');pd.set_option('display.width',250);print(S.to_string())
