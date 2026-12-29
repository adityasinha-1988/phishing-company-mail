"""Build LaTeX tables, figure and numbers from saved scores."""
import pickle,numpy as np,pandas as pd,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score as auc
S=pickle.load(open('results/final_scores.pkl','rb'));m=pd.read_pickle('results/final_mail.pkl');ps=np.load('results/final_ps.npy');sv=m.y.values.astype(bool);org=m.org.values;sub=m['sub'].values
nm={'cybersectony/phishing-email-detection-distilbert_v2.4.1':'cybersectony','aamoshdahal/email-phishing-distilbert-finetuned':'aamoshdahal','ElSlay/BERT-Phishing-Email-Model':'ElSlay','ealvaradob/bert-finetuned-phishing':'ealvaradob','MiniLM + LR (ours)':'MiniLM+LR','BGE + LR (ours)':'BGE+LR'}
def ci(h,o):
    c=pd.DataFrame(dict(h=h,o=o)).groupby('o').h.agg(['sum','size']);B=np.random.default_rng(0).multinomial(len(c),np.ones(len(c))/len(c),4000);v=(B@c['sum'].values)/np.maximum(B@c['size'].values,1);return np.quantile(v,[.025,.975])
u=lambda l,h:auc(np.r_[np.zeros(len(l)),np.ones(len(h))],np.r_[l,h]);R=[]
for n in [k for k in nm if k in S]:
    s=S[n];p=s['co'];r=dict(det=nm[n]);
    for k,q in dict(service=sv,verify=sub=='verify',notice=sub=='notice',welcome=sub=='welcome',promo=~sv).items():
        a,b=ci(p[q]>=.5,org[q]);r[k]=100*(p[q]>=.5).mean();r[k+'_lo'],r[k+'_hi']=100*a,100*b
    for k in('oth','nl','tx','inbox','tpl'):r[k]=100*(s[k]>=.5).mean()
    pp=s['pot'][ps];r['rec']=100*(pp>=.5).mean();r['auc_oth']=u(s['oth'],pp);r['auc_srv']=u(p[sv],pp);r['auc_ver']=u(p[sub=='verify'],pp)
    rc,fp=[],[]
    for sd in range(10):
        o=np.unique(org);g=dict(zip(o,np.random.default_rng(sd).permutation(len(o))));G=np.array([g[z] for z in org])
        for a,b in GroupKFold(5).split(p,groups=G):
            t=np.quantile(p[a][sv[a]],.9);rc.append((pp>t).mean());fp.append((p[b][sv[b]]>t).mean())
    r['rec10']=100*np.mean(rc);r['fpr10']=100*np.mean(fp);R.append(r)
R=pd.DataFrame(R);R.to_csv('results/final_table.csv',index=False);pd.set_option('display.width',250);print(R.round(3).T.to_string());print('n',sv.sum(),(~sv).sum(),m.org.nunique(),{k:((sub==k).sum(),len(set(org[sub==k]))) for k in('verify','notice','welcome')},len(set(org[sv])))
f=lambda r,k:f"{r[k]:.1f} & [{r[k+'_lo']:.0f}, {r[k+'_hi']:.0f}]"
open('tex/tab_main.tex','w').write('\n'.join(f"{r.det} & {r.oth:.1f} & {f(r,'service')} & {f(r,'promo')} & {r.tpl:.1f} & {r.inbox:.1f} \\\\" for _,r in R.iterrows()))
open('tex/tab_auc.tex','w').write('\n'.join(f"{r.det} & {r.rec:.1f} & {r.auc_oth:.3f} & {r.auc_srv:.3f} & {r.auc_ver:.3f} & {r.fpr10:.1f} & {r.rec10:.1f} \\\\" for _,r in R.iterrows()))
fig,ax=plt.subplots(1,4,figsize=(7.2,2.7),sharey=True);yy=np.arange(len(R))[::-1]
for a,k,t in zip(ax,('verify','notice','welcome','promo'),('Verification\n(n=%d)','Security/policy\n(n=%d)','Welcome\n(n=%d)','Promotional\n(n=%d)')):
    N=(~sv).sum() if k=='promo' else (sub==k).sum();a.errorbar(R[k],yy,xerr=[np.maximum(R[k]-R[k+'_lo'],0),np.maximum(R[k+'_hi']-R[k],0)],fmt='o',color='#1f4e79',ms=5,lw=1.4,capsize=2);a.scatter(R.oth,yy,marker='|',s=90,color='#c0504d',zorder=3)
    a.set_title(t%N,fontsize=9);a.set_xlim(-3,103);a.set_xticks([0,50,100]);a.grid(axis='x',color='#ddd',lw=.6);a.set_axisbelow(True);a.tick_params(labelsize=8);[a.spines[z].set_visible(False) for z in('top','right','left')];a.tick_params(axis='y',length=0)
ax[0].set_yticks(yy,R.det);fig.supxlabel('False-positive rate (%)',fontsize=9);fig.tight_layout();fig.savefig('tex/fig_types.pdf');fig.savefig('results/fig_types.png',dpi=130)
t=pd.read_csv('results/stage7.csv');g=[]
for i,r in t.iterrows():
    g.append(f"{ {'minilm':'MiniLM+LR','bge':'BGE+LR'}[r.rep] if i%3==0 else ''} & {r.train.replace('base','base').replace('+ ','+ ')} & {100*r.raw_service:.1f} & {100*r.raw_verify:.1f} & {100*r.fpr_service:.1f} & {100*r.fpr_verify:.1f} & {100*r.recall_service_phish:.1f} \\\\"+('\\midrule' if i==2 else ''))
open('tex/tab_fix.tex','w').write('\n'.join(g))
o=R[R.det.isin(['MiniLM+LR','BGE+LR'])].set_index('det');pb=R[~R.det.isin(['MiniLM+LR','BGE+LR'])];M,Bz=o.loc['MiniLM+LR'],o.loc['BGE+LR'];q=lambda a,b:100*t[(t.rep==a)&(t.train==b)].recall_service_phish.iloc[0]
N=dict(nCo=len(m),nOrg=m.org.nunique(),nSrv=sv.sum(),nPro=(~sv).sum(),nSrvOrg=len(set(org[sv])),minOth=f'{R.oth.min():.1f}',maxOth=f'{R.oth.max():.1f}',minSrv=f'{R.service.min():.0f}',maxSrv=f'{R.service.max():.0f}',verM=f'{M.verify:.0f}',verB=f'{Bz.verify:.0f}',welM=f'{M.welcome:.0f}',welB=f'{Bz.welcome:.0f}',minWelP=f'{pb.welcome.min():.0f}',maxWelP=f'{pb.welcome.max():.0f}',minProP=f'{pb.promo.min():.0f}',maxProP=f'{pb.promo.max():.0f}',minRecT=f'{R.rec10.min():.0f}',maxRecT=f'{R.rec10.max():.0f}',recBaseM=f"{q('minilm','base'):.1f}",recCoM=f"{q('minilm','+ company mail'):.1f}",recBaseB=f"{q('bge','base'):.1f}",recCoB=f"{q('bge','+ company mail'):.1f}")
open('tex/numbers.tex','w').write('\n'.join('\\newcommand{\\%s}{%s}'%(k,v) for k,v in N.items()));print(N)
