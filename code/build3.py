import re,glob,html,numpy as np,pandas as pd,torch
from sentence_transformers import SentenceTransformer
torch.set_num_threads(2)
def clean(s,b):
    s=html.unescape((s or '')+'. '+(b or ''));s=re.sub(r'<<[^>]*>>|https?://\S+|www\.\S+|\S+@\S+|<[^>]+>|\[[^\]]{1,40}\]',' ',s)
    return re.sub(r'\s+',' ',re.sub(r'\d+','0',s)).strip()
EN=set('the and to of you is in for this that we your are with on'.split());en=lambda t:sum(w in EN for w in t.lower().split()[:150])/max(1,len(t.split()[:150]))>.08
out=[]
r=pd.read_parquet(glob.glob('data/rlist/data/*.parquet')[0]);r['year']=pd.to_numeric(r.content.str.extract(r'Date:.{0,20}?((?:19|20)\d\d)')[0]);r=r[r.year.between(1998,2024)]
r['per']=pd.cut(r.year,[1997,2002,2006,2010,2014,2018,2021,2024],labels=['1998-2002','2003-06','2007-10','2011-14','2015-18','2019-21','2022-24']).astype(str)
def body(c):
    p=c.split('\n\n',1)[-1];p='\n'.join(l for l in p.split('\n') if not re.match(r'\s*[>|]|.*(wrote|writes):\s*$|On .{10,90}$',l));return re.split(r'\n-- ?\n|_{20,}|\[\[alternative HTML',p)[0]
r=r.groupby('per').sample(300,random_state=0);out.append(pd.DataFrame(dict(genre='mailing list (R-help)',year=r.year,per=r.per,g=r.sender,t=[clean(re.sub(r'\[R\]|Re:','',s or ''),body(c)) for s,c in zip(r.subject,r.content)])))
n=pd.read_pickle('data/nl/pages.pkl');n['per']=pd.cut(n.year,[2012,2015,2018,2021,2023,2026],labels=['2013-15','2016-18','2019-21','2022-23','2024-26']).astype(str)
out.append(pd.DataFrame(dict(genre='newsletter',year=n.year,per=n.per,g=n.g,t=[clean(a,b) for a,b in zip(n.subject,n.body)])))
p=pd.read_pickle('data/pol/sample.pkl');p['per']=pd.cut(p.year,[2000,2020,2022,2024,2026],labels=['to 2020','2021-22','2023-24','2025-26']).astype(str);out.append(pd.DataFrame(dict(genre='political',year=p.year,per=p.per,g=p.domain,t=[clean(a,b) for a,b in zip(p.subject,p.body)])))
# old (2007/2002) legit mail split by account/transaction wording, same rule applied to the 2024+ manual seeds in the test script
K=r'\b(your account|log ?in|sign in|password|verify|verification|security alert|your order|order confirmation|invoice|payment|receipt|subscription|shipped|delivery|billing)\b'
for f,y in(('TREC_07',2007),('SpamAssasin',2002)):
    x=pd.read_csv(f'data/aura/{f}.csv');x=x[(x.label==0)].drop_duplicates('body');x['t']=[clean(a,b) for a,b in zip(x.subject.fillna(''),x.body.fillna(''))];x=x[x.t.str.split().str.len().between(10,400)&x.t.map(en)]
    k=x.t.str.lower().str.findall(K).map(lambda l:len(set(l)))>=2
    for nm,q in((f'{y} account/transaction',x[k]),(f'{y} other',x[~k])):
        q=q.sample(min(400,len(q)),random_state=0);out.append(pd.DataFrame(dict(genre='old '+nm,year=y,per=str(y),g=q.sender.fillna('?'),t=q.t)))
d=pd.concat(out,ignore_index=True);d=d[(d.t.str.split().str.len()>=10)&d.t.map(en)].drop_duplicates('t').reset_index(drop=True);d.to_pickle('results/table3.pkl');print(d.groupby(['genre','per']).size().to_string(),flush=True)
for n,m in(('minilm','sentence-transformers/all-MiniLM-L6-v2'),('bge','BAAI/bge-small-en-v1.5')):
    M=SentenceTransformer(m,device='cpu');M.max_seq_length=256;np.save(f'results/{n}3.npy',M.encode(d.t.tolist(),batch_size=64,normalize_embeddings=True,show_progress_bar=False))
