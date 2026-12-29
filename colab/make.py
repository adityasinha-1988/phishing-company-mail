import pandas as pd,numpy as np,json,gzip,base64,re
src=open('code/build3.py').read();exec(re.search(r"^EN=.*$",src,re.M).group(0))
d=pd.read_pickle('results/table.pkl');pf=d[d.set=='pf'];tr=pf[(pf.ai==0)&(pf.src!='Manual')];ib=pf[(pf.ai==0)&(pf.src=='Manual')&(pf.y==0)&pf.t.map(en)]
m=pd.read_pickle('results/table5.pkl');L=pd.read_csv('results/labels_claude_original.csv').set_index('id');lab=m.id.map(L.label);keep=~((lab=='Pakka nahi')|(lab.isna()&m.svc));m=m.assign(lab=lab,sub=m.id.map(L['sub']).fillna(''))[keep]
w=pd.read_pickle('results/table4.pkl');x=pd.read_pickle('results/table3.pkl');o=x[x.genre.isin(['political','mailing list (R-help)','old 2002 other'])].sample(800,random_state=0)
c=lambda t:' '.join(t.split()[:260])
D=dict(train_t=[c(t) for t in tr.t],train_y=[int(v) for v in tr.y],company=[dict(t=c(r.t),org=r.org,service=bool(r.lab=='Service' if isinstance(r.lab,str) else r.svc),sub=r.sub) for r in m.itertuples()],tpl=[c(t) for t in w[w.kind=='tpl'].t],pot_svc=[c(t) for t in w[(w.kind=='pot')&w.svc].t],pot_rest=[c(t) for t in w[(w.kind=='pot')&~w.svc].t],ordinary=[c(t) for t in o.t],inbox=[c(t) for t in ib.t])
print({k:len(v) for k,v in D.items()},sum(q['service'] for q in D['company']))
b=base64.b64encode(gzip.compress(json.dumps(D,ensure_ascii=False).encode(),9)).decode();print('MB',len(b)/1e6)
ld="import base64,gzip,json\nD=json.loads(gzip.decompress(base64.b64decode(BLOB)))\nprint({k:len(v) for k,v in D.items()})"
cell=lambda s,cid:dict(cell_type='code',id=cid,execution_count=None,metadata={'cellView':'form'} if cid=='data' else {},outputs=[],source=s.splitlines(True))
md=dict(cell_type='markdown',id='intro',metadata={},source=["# Phishing paper: GPU test\n","1. **Runtime > Change runtime type > T4 GPU** (Save)\n","2. **Runtime > Run all**\n","3. Tab khula rakhein. Ant mein `colab_results.json` download hogi, use Claude chat mein attach kar dein.\n\n","Beech mein ruk jaye to dobara **Run all** dabayein, jab tak session wahi hai kaam wahin se aage badhega."])
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(accelerator='GPU',colab=dict(provenance=[],gpuType='T4'),kernelspec=dict(name='python3',display_name='Python 3')),cells=[md,cell('#@title Data\nBLOB="'+b+'"\n'+ld,'data'),cell(open('colab/run.py').read(),'run'),cell("from google.colab import files\nfiles.download('colab_results.json')",'dl')])
json.dump(nb,open('colab/Phishing_GPU_test.ipynb','w'),ensure_ascii=False);json.dump(D,open('colab/data.json','w'))
