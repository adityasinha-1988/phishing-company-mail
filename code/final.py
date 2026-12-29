"""Final evaluation. All detectors, corrected labels, one table. Scores are saved so every number in the paper can be regenerated."""
import os;os.environ['HF_HUB_OFFLINE']='1'
import re,json,pickle,numpy as np,pandas as pd,torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
from transformers import AutoTokenizer,AutoModelForSequenceClassification as AM
torch.set_num_threads(2);src=open('code/build3.py').read();exec(re.search(r"^EN=.*$",src,re.M).group(0))
m=pd.read_pickle('results/table5.pkl');L=pd.read_csv('results/labels_claude.csv').set_index('id');lab=m.id.map(L.label);keep=~((lab=='Pakka nahi')|(lab.isna()&m.svc)).values
E5={n:np.load(f'results/{n}5.npy')[keep] for n in('minilm','bge')};m['sub']=m.id.map(L['sub']).fillna('');m['y']=np.where(lab.notna(),lab=='Service',m.svc);m=m[keep].reset_index(drop=True);sv=m.y.values.astype(bool)
w=pd.read_pickle('results/table4.pkl');x=pd.read_pickle('results/table3.pkl');d=pd.read_pickle('results/table.pkl');P=(d.set=='pf').values;pf=d[P].reset_index(drop=True);y=pf.y.values
ib=((pf.src=='Manual')&(pf.y==0)&(pf.ai==0)&pf.t.map(en)).values;tp=(w.kind=='tpl').values;po=(w.kind=='pot').values;ps=w.svc.values[po]
oth=x.genre.isin(['political','mailing list (R-help)','old 2002 other']).values;nl=(x.genre=='newsletter').values;tx=(x.genre=='old 2007 account/transaction').values
S={}
for n in('minilm','bge'):
    Z=np.load(f'results/{n}.npy').astype(float)[P];X=np.load(f'results/{n}3.npy').astype(float);W=np.load(f'results/{n}4.npy');T0=np.where((pf.ai==0).values&(pf.src!='Manual').values)[0];a={}
    for s in range(10):
        t=np.random.default_rng(s).choice(T0,len(T0));c=LogisticRegression(C=10,max_iter=3000,class_weight='balanced').fit(Z[t],y[t])
        for k,V in dict(co=E5[n],inbox=Z[ib],tpl=W[tp],pot=W[po],oth=X[oth],nl=X[nl],tx=X[tx]).items():a[k]=a.get(k,0)+c.predict_proba(V)[:,1]/10
    S[{'minilm':'MiniLM + LR (ours)','bge':'BGE + LR (ours)'}[n]]=a
T_={'co':m.t,'inbox':pf.t[ib],'tpl':w.t[tp],'pot':w.t[po],'oth':x.t[oth],'nl':x.t[nl].sample(400,random_state=0),'tx':x.t[tx]}
print({k:len(v) for k,v in T_.items()},'train',np.bincount(y[T0]),flush=True)
pickle.dump(S,open('results/final_scores.pkl','wb'))
for n in('cybersectony/phishing-email-detection-distilbert_v2.4.1','aamoshdahal/email-phishing-distilbert-finetuned','ElSlay/BERT-Phishing-Email-Model','ealvaradob/bert-finetuned-phishing'):
    T=AutoTokenizer.from_pretrained(n);M=AM.from_pretrained(n).eval();S[n]={}
    for k,t in T_.items():
        t=t.tolist();o=[]
        for i in range(0,len(t),16):
            b=T(t[i:i+16],truncation=True,max_length=256,padding=True,return_tensors='pt')
            with torch.no_grad():o.append(M(**{q:v for q,v in b.items() if q!='token_type_ids' or 'distil' not in M.config.model_type}).logits.softmax(-1).numpy()[:,1])
        S[n][k]=np.concatenate(o)
    print(n,flush=True);pickle.dump(S,open('results/final_scores.pkl','wb'))
m.drop(columns=['t']).to_pickle('results/final_mail.pkl');np.save('results/final_ps.npy',ps);print('DONE')
