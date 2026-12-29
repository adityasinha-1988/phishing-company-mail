"""Stage 5. Real mail sent to test accounts by ~110 companies (Seidenberger et al. 2024). Company-level bootstrap; at most 10 promotions per company."""
import re,time,numpy as np,pandas as pd,torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer,AutoModelForSequenceClassification as AM
torch.set_num_threads(2);m=pd.read_pickle('results/mail150.pkl')
pr=m[~m.svc].groupby('org',group_keys=False)[m.columns.tolist()].apply(lambda q:q.sample(min(10,len(q)),random_state=0));m=pd.concat([m[m.svc],pr]).reset_index(drop=True);m.to_pickle('results/table5.pkl')
print('service',m.svc.sum(),'promo',(~m.svc).sum(),'orgs',m.org.nunique(),flush=True)
w=pd.read_pickle('results/table4.pkl');x=pd.read_pickle('results/table3.pkl');d=pd.read_pickle('results/table.pkl');P=(d.set=='pf').values;pf=d[P].reset_index(drop=True)
pot=w[w.kind=='pot'];ps=w.svc[w.kind=='pot'].values;sv=m.svc.values
def ci(hit,org):
    c=pd.DataFrame(dict(h=hit,o=org)).groupby('o').h.agg(['sum','size']);B=np.random.default_rng(0).multinomial(len(c),np.ones(len(c))/len(c),4000);v=(B@c['sum'].values)/(B@c['size'].values);return f'{np.mean(hit):.3f} [{np.quantile(v,.025):.2f},{np.quantile(v,.975):.2f}]'
u=lambda l,h:round(auc(np.r_[np.zeros(len(l)),np.ones(len(h))],np.r_[l,h]),3)
def rep(nm,pm,pp,po):
    thr=np.quantile(pm[sv],.9);r=dict(det=nm,fpr_service=ci(pm[sv]>=.5,m.org[sv]),fpr_promo=ci(pm[~sv]>=.5,m.org[~sv]),fpr_other=round((po>=.5).mean(),3),rec_pot_svc=round((pp[ps]>=.5).mean(),3),rec_pot_all=round((pp>=.5).mean(),3),auc_service_v_potsvc=u(pm[sv],pp[ps]),auc_other_v_potsvc=u(po,pp[ps]),rec_potsvc_at10fpr_service=round((pp[ps]>thr).mean(),3));print(r,flush=True);return r
rows=[];hu=(pf.ai==0).values;man=(pf.src=='Manual').values;y=pf.y.values
for n,mm in(('minilm','sentence-transformers/all-MiniLM-L6-v2'),('bge','BAAI/bge-small-en-v1.5')):
    M=SentenceTransformer(mm,device='cpu');M.max_seq_length=256;E=M.encode(m.t.tolist(),batch_size=64,normalize_embeddings=True,show_progress_bar=False).astype(float)
    Z=np.load(f'results/{n}.npy').astype(float)[P];X=np.load(f'results/{n}3.npy').astype(float);W=np.load(f'results/{n}4.npy');T0=np.where(hu&~man)[0];tp=W[(w.kind=='tpl').values];Wp=W[(w.kind=='pot').values];Xo=X[x.genre.isin(['political','mailing list (R-help)','old 2002 other']).values]
    for nm in('base','+templates','+real mail of OTHER companies','+both'):
        A=np.zeros(len(E));B=np.zeros(len(Wp));C=np.zeros(len(Xo));k=0
        for s in range(3):
            rng=np.random.default_rng(s);o=m.org.unique();pm=dict(zip(o,rng.permutation(len(o))))
            for a,b in GroupKFold(5).split(E,groups=m.org.map(pm)):
                t=rng.choice(T0,len(T0));e=[Z[t]]+([tp] if nm in('+templates','+both') else [])+([E[a]] if 'real' in nm or 'both' in nm else []);yy=np.r_[y[t],np.zeros(sum(map(len,e[1:])))]
                c=LogisticRegression(C=10,max_iter=3000,class_weight='balanced').fit(np.vstack(e),yy);A[b]+=c.predict_proba(E[b])[:,1]/3;B+=c.predict_proba(Wp)[:,1];C+=c.predict_proba(Xo)[:,1];k+=1
        rows.append(rep(f'{n} {nm}',A,B/k,C/k))
oth=x[x.genre.isin(['political','mailing list (R-help)','old 2002 other'])].sample(300,random_state=0).t.tolist()
for n in('cybersectony/phishing-email-detection-distilbert_v2.4.1','aamoshdahal/email-phishing-distilbert-finetuned','ElSlay/BERT-Phishing-Email-Model','ealvaradob/bert-finetuned-phishing'):
    T=AutoTokenizer.from_pretrained(n);M=AM.from_pretrained(n).eval()
    def sc(t):
        o=[]
        for i in range(0,len(t),16):
            b=T(t[i:i+16],truncation=True,max_length=256,padding=True,return_tensors='pt')
            with torch.no_grad():o.append(M(**{k:v for k,v in b.items() if k!='token_type_ids' or 'distil' not in M.config.model_type}).logits.softmax(-1).numpy()[:,1])
        return np.concatenate(o)
    rows.append(rep(n.split('/')[0],sc(m.t.tolist()),sc(pot.t.tolist()),sc(oth)));pd.DataFrame(rows).to_csv('results/stage5.csv',index=False)
print('DONE')
