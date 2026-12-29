import sqlite3,re,html,pandas as pd
from bs4 import BeautifulSoup
src=open('code/build3.py').read();exec('import html\n'+re.search(r'def clean.*?\n    return[^\n]*',src,re.S).group(0));exec(re.search(r"^EN=.*$",src,re.M).group(0))
c=sqlite3.connect('file:data/mail150/x/email_database.sqlite?mode=ro',uri=True)
d=pd.read_sql('select id,domain_name dom,subject,email_body b,cleaned_html_body h,sector from emails',c)
def fix(b,h):
    t=b if b and len(b)>=40 else (h or '')
    if re.search(r'<(html|table|div|p)\b',t,re.I):t=BeautifulSoup(t,'html.parser').get_text(' ')
    t=re.sub(r'/\*.*?\*/',' ',t,flags=re.S)
    for _ in range(3):t=re.sub(r'[^{}\n]*\{[^{}]*\}',' ',t)
    return re.sub(r'[\u200b-\u200f\u034f\u00ad\ufeff\u2007\u00a0]+',' ',t)
d['t']=[clean('',fix(b,h)).lstrip('. ') for b,h in zip(d.b,d.h)]
d['org']=d.dom.map(lambda x:'.'.join(x.split('.')[-3:] if re.search(r'\.co\.\w\w$',x) else x.split('.')[-2:]))
d=d[(d.t.str.split().str.len()>=10)&d.t.map(en)].copy();d['k']=d.t.str.lower().str.replace(r'[^a-z ]','',regex=True).str[:160];d=d.drop_duplicates('k')
R=r"\b(verify|verification|confirm(ed|ation)?( your)?|passcode|password|security (code|alert)|sign[- ]?in|log[- ]?in|login|new device|activate|welcome to|your account|account (was|has|is|created|update)|terms of (use|service)|user agreement|privacy (policy|notice|statement)|receipt|invoice|your (order|payment|subscription|trial)|registration|email address)\b"
X=r"%|\b(off|sale|deal|save|savings|shop|gift|black friday|\$\d)\b"
s=d.subject.fillna('');d['svc']=s.str.contains(R,case=False,regex=True)&~s.str.contains(X,case=False,regex=True)
d.drop(columns=['b','h','k']).to_pickle('results/mail150.pkl')
print('english unique',len(d),'orgs',d.org.nunique(),'service',d.svc.sum(),'service orgs',d[d.svc].org.nunique());print(d[d.svc].org.value_counts().head(12).to_dict())
print(d[d.svc].subject.sample(70,random_state=0).str[:65].tolist());print(d[d.svc].t.sample(4,random_state=1).str[:250].tolist())
