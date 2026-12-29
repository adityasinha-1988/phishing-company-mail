# Fine-tuned transformers: does company mail in training help on unseen companies?
import json,os,time,random,numpy as np,torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
QUICK=os.environ.get('QUICK')=='1'
dev='cuda' if torch.cuda.is_available() else 'cpu'
assert QUICK or dev=='cuda','GPU chalu nahi hai: Runtime > Change runtime type > T4 GPU'
MODELS=['distilbert-base-uncased'] if QUICK else ['distilbert-base-uncased','roberta-base']
SEEDS=1 if QUICK else 3;OUT='colab_results.json'
C=D['company'];org=np.array([c['org'] for c in C]);srv=np.array([c['service'] for c in C]);sub=np.array([c['sub'] for c in C]);CT=[c['t'] for c in C]
TT,TY,TPL=D['train_t'],D['train_y'],D['tpl']
if QUICK:TT,TY,TPL=TT[::60],TY[::60],TPL[::60]
TESTS={k:(D[k][::40] if QUICK else D[k]) for k in('pot_svc','pot_rest','ordinary','inbox','tpl')}
done=json.load(open(OUT)) if os.path.exists(OUT) else {}
def fit(name,texts,y,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    M=AutoModelForSequenceClassification.from_pretrained(name,num_labels=2).to(dev)
    y=np.array(y);w=torch.tensor(len(y)/(2*np.bincount(y,minlength=2)),dtype=torch.float32,device=dev)
    def col(b):e=tok([x for x,_ in b],truncation=True,max_length=256,padding=True,return_tensors='pt');e['labels']=torch.tensor([int(z) for _,z in b]);return e
    L=DataLoader(list(zip(texts,y)),batch_size=16,shuffle=True,collate_fn=col,generator=torch.Generator().manual_seed(seed))
    ep=1 if QUICK else 3;opt=torch.optim.AdamW(M.parameters(),lr=2e-5,weight_decay=.01);n=ep*len(L);sch=get_linear_schedule_with_warmup(opt,n//10,n);sc=torch.amp.GradScaler(dev,enabled=dev=='cuda');M.train()
    for _ in range(ep):
        for b in L:
            b={k:v.to(dev) for k,v in b.items()};lab=b.pop('labels')
            with torch.autocast(dev,enabled=dev=='cuda',dtype=torch.float16 if dev=='cuda' else torch.bfloat16):lo=M(**b).logits
            loss=torch.nn.functional.cross_entropy(lo.float(),lab,weight=w)
            sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(M.parameters(),1.0);sc.step(opt);sc.update();sch.step();opt.zero_grad()
    M.eval();return M
@torch.no_grad()
def score(M,t):
    # logit difference: finer than a saturated probability, so a threshold can still separate messages. 0 equals probability 0.5
    o=[]
    for i in range(0,len(t),64):
        e=tok(list(t[i:i+64]),truncation=True,max_length=256,padding=True,return_tensors='pt').to(dev)
        with torch.autocast(dev,enabled=dev=='cuda',dtype=torch.float16 if dev=='cuda' else torch.bfloat16):l=M(**e).logits.float()
        o.append((l[:,1]-l[:,0]).cpu().numpy())
    return np.concatenate(o)
def scores(M):return {k:score(M,v) for k,v in TESTS.items()}
f=lambda a:[round(float(v),4) for v in a]
for name in MODELS:
    tok=AutoTokenizer.from_pretrained(name)
    for s in range(SEEDS):
        g0=np.unique(org);perm=dict(zip(g0,np.random.default_rng(s).permutation(len(g0))));G=np.array([perm[o] for o in org]);folds=list(GroupKFold(2 if QUICK else 5).split(CT,groups=G))
        for cond in('base','templates'):
            k=f'{name}|{cond}|{s}'
            if k in done:continue
            t0=time.time();ex=TPL if cond=='templates' else [];M=fit(name,TT+ex,TY+[0]*len(ex),s);p=score(M,CT);te=scores(M)
            # this model never sees company mail, so training companies' scores can set the threshold directly
            done[k]=dict(company=f(p),thr=[float(np.quantile(p[a][srv[a]],.9)) for a,b in folds],tests={q:f(v) for q,v in te.items()});del M
            json.dump(done,open(OUT,'w'));print(k,round(time.time()-t0),'s',flush=True)
        for fi,(a,b) in enumerate(folds):
            k=f'{name}|company|{s}|{fi}'
            if k in done:continue
            t0=time.time();q=np.zeros(len(a))
            for i,j in GroupKFold(2 if QUICK else 3).split(a,groups=G[a]):
                M=fit(name,TT+[CT[z] for z in a[i]],TY+[0]*len(i),s);q[j]=score(M,[CT[z] for z in a[j]]);del M
            M=fit(name,TT+[CT[z] for z in a],TY+[0]*len(a),s)
            done[k]=dict(idx=[int(z) for z in b],company=f(score(M,[CT[z] for z in b])),thr=float(np.quantile(q[srv[a]],.9)),tests={u:f(v) for u,v in scores(M).items()});del M
            json.dump(done,open(OUT,'w'));print(k,round(time.time()-t0),'s',flush=True)
def summ(name):
    print('\n==',name,'(%)');print(f"{'training':12}{'FPR.5 service':>15}{'FPR.5 verify':>14}{'ordinary':>10}{'recall.5':>10}{'cal FPR':>9}{'cal recall':>12}")
    for cond in('base','templates','company'):
        r=[]
        for s in range(SEEDS):
            g0=np.unique(org);perm=dict(zip(g0,np.random.default_rng(s).permutation(len(g0))));G=np.array([perm[o] for o in org])
            for fi,(a,b) in enumerate(GroupKFold(2 if QUICK else 5).split(CT,groups=G)):
                d=done.get(f'{name}|company|{s}|{fi}' if cond=='company' else f'{name}|{cond}|{s}')
                if not d:continue
                p=np.array(d['company']) if cond=='company' else np.array(d['company'])[b];t=d['thr'] if cond=='company' else d['thr'][fi];sv=srv[b];v=sub[b]=='verify';po=np.array(d['tests']['pot_svc'])
                r.append([(p[sv]>=0).mean(),(p[v]>=0).mean(),(np.array(d['tests']['ordinary'])>=0).mean(),(po>=0).mean(),(p[sv]>t).mean(),(po>t).mean()])
        if r:m=100*np.nanmean(r,0);print(f"{cond:12}{m[0]:15.1f}{m[1]:14.1f}{m[2]:10.1f}{m[3]:10.1f}{m[4]:9.1f}{m[5]:12.1f}")
for n in MODELS:summ(n)
print('\nHO GAYA. File:',OUT)
