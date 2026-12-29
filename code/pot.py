import re,os,random,email,glob,pandas as pd
from email import policy
from bs4 import BeautifulSoup
F=sorted(glob.glob('data/pot/**/*.eml',recursive=True));random.seed(1);F=random.sample(F,min(6000,len(F)));o=[]
EN=set('the and to of you is in for this that we your are with on has been'.split());en=lambda t:sum(w in EN for w in t.lower().split()[:150])/max(1,len(t.split()[:150]))>.12
for f in F:
    try:
        m=email.message_from_bytes(open(f,'rb').read(),policy=policy.default);b=m.get_body(('html','plain'));c=b.get_content()
        if b.get_content_subtype()=='html':
            z=BeautifulSoup(c,'html.parser');[q.decompose() for q in z(['script','style','head','title'])];c=z.get_text(' ')
        y=re.search(r'20[12]\d',str(m['date'] or ''));o.append((os.path.basename(f),str(m['subject'] or ''),re.sub(r'phishing@pot|phishing\s*pot',' ',re.sub(r'\s+',' ',c),flags=re.I).strip(),int(y.group(0)) if y else None))
    except Exception:pass
q=pd.DataFrame(o,columns=['file','subject','body','year']);q=q[q.body.str.split().str.len().between(12,600)&q.body.map(en)];q['k']=q.body.str.lower().str.replace(r'[^a-z ]','',regex=True).str[:160];q=q.drop_duplicates('k');q.to_pickle('data/tpl/pot.pkl')
print('parsed',len(o),'english unique',len(q),q.year.value_counts().sort_index().to_dict());print(q.subject.sample(30,random_state=0).str[:60].tolist())
