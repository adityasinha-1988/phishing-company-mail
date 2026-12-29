"""Fine-tuned transformers: re-score the saved GPU run with the reviewed labels, add company-level intervals, write the table."""
import json,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score as auc
R=json.load(open('results/colab_results.json'))
m=pd.read_pickle('results/table5.pkl').reset_index(drop=True)
def lab(f):
    L=pd.read_csv(f).set_index('id');l=m.id.map(L.label);keep=(~((l=='Pakka nahi')|(l.isna()&m.svc))).values
    return keep,np.where(l.notna(),l=='Service',m.svc).astype(bool),m.id.map(L['sub']).fillna('').values
k0,y0,s0=lab('results/labels_claude_original.csv');k1,y1,s1=lab('results/labels_claude.csv')
org=m.org.values[k0];assert len(org)==595
J=json.load(open('colab/data.json'))['company'];assert [c['org'] for c in J]==list(org) and [c['service'] for c in J]==list(y0[k0])
def folds(s):  # test folds as saved by the run (scikit-learn versions break ties between companies differently)
    T=[np.array(R[f'distilbert-base-uncased|company|{s}|{f}']['idx']) for f in range(5)];assert sorted(np.concatenate(T))==list(range(len(org)))
    out=[(np.setdiff1d(np.arange(len(org)),b),b) for b in T]
    for a,b in out:assert not set(org[a])&set(org[b])
    return out
def run(y,sub,tag):
    rows,msg=[],[]
    for n in('distilbert-base-uncased','roberta-base'):
        for c in('base','templates','company'):
            for s in range(3):
                for f,(a,b) in enumerate(folds(s)):
                    d=R[f'{n}|{c}|{s}|{f}' if c=='company' else f'{n}|{c}|{s}'];po=np.array(d['tests']['pot_svc']);pr=np.array(d['tests']['pot_rest']);od=np.array(d['tests']['ordinary'])
                    if c=='company':assert d['idx']==list(b);p=np.array(d['company']);t=d['thr']  # threshold as saved by the run
                    else:q=np.array(d['company']);p=q[b];t=np.quantile(q[a][y[a]],.9)
                    al=np.r_[po,pr];sv=y[b];rows.append(dict(model=n,train=c,seed=s,fold=f,raw_rec=(po>=0).mean(),ordinary=(od>=0).mean(),recall=(po>t).mean(),recall_all=(al>t).mean(),ord_cal=(od>t).mean(),auc=auc(np.r_[np.zeros(sv.sum()),np.ones(len(po))],np.r_[p[sv],po])))
                    msg+=[dict(model=n,train=c,seed=s,org=org[i],sv=y[i],ver=sub[i]=='verify',raw=v>=0,cal=v>t) for i,v in zip(b,p)]
    F,M=pd.DataFrame(rows),pd.DataFrame(msg);out=[]
    for (n,c),g in F.groupby(['model','train'],sort=False):
        q=M[(M.model==n)&(M.train==c)];z=q[q.sv];r=dict(model=n,train=c)
        def ci(x):
            a=x.groupby('org').v.agg(['sum','size']);B=np.random.default_rng(0).multinomial(len(a),np.ones(len(a))/len(a),4000);return 100*np.quantile((B@a['sum'].values)/np.maximum(B@a['size'].values,1),[.025,.975])
        for k,e in dict(raw_service=(z,'raw'),raw_verify=(z[z.ver],'raw'),fpr_service=(z,'cal'),fpr_verify=(z[z.ver],'cal'),raw_promo=(q[~q.sv],'raw')).items():
            x=e[0].assign(v=e[0][e[1]].astype(float));r[k]=100*x.v.mean();r[k+'_lo'],r[k+'_hi']=ci(x)
        for k in('raw_rec','ordinary','recall','recall_all','ord_cal'):r[k]=100*g[k].mean()
        w=100*g.groupby('seed').recall.mean();r['recall_min'],r['recall_max']=w.min(),w.max();r['auc']=g.auc.mean();r['labels']=tag;out.append(r)
    return pd.DataFrame(out)
A=run(y0[k0],s0[k0],'before review');B=run((y1&k1)[k0],s1[k0],'reviewed')
pd.set_option('display.width',250);print(A.round(1).T.to_string());print(B.round(3).T.to_string());print('service',(y1&k1)[k0].sum(),'missing',(k1&~k0).sum(),'dropped',(k0&~k1).sum())
B.drop(columns='labels').round(4).to_csv('results/finetune.csv',index=False)
nm={'distilbert-base-uncased':'DistilBERT','roberta-base':'RoBERTa'};tl={'base':'base','templates':'+ templates','company':'+ company mail'};g=[]
for i,r in B.iterrows():g.append(f"{nm[r.model] if i%3==0 else ''} & {tl[r.train]} & {r.raw_service:.1f} & [{r.raw_service_lo:.0f}, {r.raw_service_hi:.0f}] & {r.raw_rec:.1f} & {r.auc:.3f} & {r.fpr_service:.1f} & {r.recall:.1f} & {r.recall_min:.1f}--{r.recall_max:.1f} \\\\"+('\\midrule' if i==2 else ''))
open('tex/tab_ft.tex','w').write('\n'.join(g))
q=B.set_index(['model','train']);D,Q='distilbert-base-uncased','roberta-base'
with open('tex/numbers.tex','a') as f:
    for k,v in dict(ftBaseD=q.recall[D,'base'],ftCoD=q.recall[D,'company'],ftBaseR=q.recall[Q,'base'],ftCoR=q.recall[Q,'company']).items():f.write('\n\\newcommand{\\%s}{%.1f}'%(k,v))
