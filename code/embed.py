"""Build one table of emails and frozen sentence embeddings."""
import json,re,html,sys,numpy as np,pandas as pd,torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from scipy.sparse.csgraph import connected_components
torch.set_num_threads(2); R='data/'
def clean(s,b):
    s=html.unescape((s or '')+'. '+(b or '')); s=re.sub(r'<<[^>]*>>|https?://\S+|www\.\S+|\S+@\S+|<[^>]+>|\[[^\]]{1,40}\]',' ',s)
    return re.sub(r'\s+',' ',re.sub(r'\d+','0',s)).strip()
D=json.load(open(R+'PhishFuzzer/DataSet_Creation/5_RePhrase/emails_expanded_2026_Gemini.json'))
a=pd.DataFrame([dict(set='pf',sid=x['Original_ID'],y=int(x['Type']=='Phishing'),ai=int(x['Created by']=='LLM'),gen='gemini' if x['Created by']=='LLM' else 'human',ent=str(x.get('Entity_Type')),length=str(x.get('Length_Type')),year=x['Year'],src=str(x['Source']),t=clean(x['Subject'],x['Body'])) for x in D if x['Type']!='Spam'])
a.loc[a.ai==1,['year','src']]=None
bad=set(a[a.t.str.split().str.len()<5].sid);a=a[~a.sid.isin(bad)]
o=a[a.ai==0].drop_duplicates('t');a=a[a.sid.isin(o.sid)];o=o.reset_index(drop=True)
X=TfidfVectorizer(analyzer='char_wb',ngram_range=(4,4),max_features=60000).fit_transform(o.t)
lab=connected_components(NearestNeighbors(radius=.2,metric='cosine').fit(X).radius_neighbors_graph(X))[1]
a['g']=a.sid.map(dict(zip(o.sid,lab)));yr=dict(zip(o.sid,o.year));a['year']=a.sid.map(yr);a['src']=a.sid.map(dict(zip(o.sid,o.src)))
e=pd.read_json(R+'ephish/ephishLLM.json');e=e[e.Language=='en'].drop_duplicates('Body');e=e.groupby('type').sample(2000,random_state=0)
e=pd.DataFrame(dict(set='ephish',y=e.type,ai=1,gen='ephish',t=[clean(s,b) for s,b in zip(e.Subject,e.Body)]))
g=pd.read_csv(R+'gut/data/llm_corpus_sampled.csv').drop_duplicates('body').groupby('model').sample(1000,random_state=0)
g=pd.DataFrame(dict(set='gut',y=1,ai=1,gen=g.model,t=[clean(s,b) for s,b in zip(g.subject.fillna(''),g.body)]))
d=pd.concat([a,e,g],ignore_index=True);d.to_pickle('results/table.pkl');print(d.groupby(['set','gen','y']).size(),flush=True)
for n,m in(('minilm','sentence-transformers/all-MiniLM-L6-v2'),('bge','BAAI/bge-small-en-v1.5')):
    M=SentenceTransformer(m,device='cpu');M.max_seq_length=256
    np.save(f'results/{n}.npy',M.encode(d.t.tolist(),batch_size=64,normalize_embeddings=True));print(n,'done',flush=True)
