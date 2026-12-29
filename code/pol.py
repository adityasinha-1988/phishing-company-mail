import apsw,requests,random,pandas as pd,sys
S=requests.Session();base='https://huggingface.co/datasets/dpwillis/political-emails-db/resolve/main/'
class F:
    def __init__(s,n):s.u=base+n;r=S.get(s.u,headers={'Range':'bytes=0-0'});s.n=int(r.headers['Content-Range'].split('/')[1]);s.c={}
    def xRead(s,a,o):
        B=1<<16;out=b''
        for b in range(o//B,(o+a-1)//B+1):
            if b not in s.c:s.c[b]=S.get(s.u,headers={'Range':f'bytes={b*B}-{min(s.n,(b+1)*B)-1}'},timeout=60).content
            out+=s.c[b]
        k=o-(o//B)*B;return out[k:k+a]
    def xFileSize(s):return s.n
    def xClose(s):pass
    def xLock(s,l):pass
    def xUnlock(s,l):pass
    def xCheckReservedLock(s):return False
    def xFileControl(s,o,p):return False
    def xSectorSize(s):return 4096
    def xDeviceCharacteristics(s):return 0
class V(apsw.VFS):
    def __init__(s):super().__init__('http','')
    def xOpen(s,n,f):f[1]=f[0];return F(n if isinstance(n,str) else n.filename())
    def xAccess(s,p,f):return False
    def xFullPathname(s,n):return n
v=V();c=apsw.Connection('file:emails.db?immutable=1',flags=apsw.SQLITE_OPEN_READONLY|apsw.SQLITE_OPEN_URI,vfs='http')
m=c.execute('select max(rowid) from email_text').fetchone()[0];print('rows',m,flush=True);random.seed(0);out=[]
for i in range(900):
    try:
        r=c.execute('select unique_id,subject,clean_body from email_text where rowid=?',(random.randint(1,m),)).fetchone()
        if not r:continue
        y=c.execute('select year,domain from emails where unique_id=?',(r[0],)).fetchone();out.append((*r,*y))
    except Exception as e:print(repr(e)[:120],flush=True);break
    if i%50==49:pd.DataFrame(out,columns=['id','subject','body','year','domain']).to_pickle('data/pol/sample.pkl')
d=pd.DataFrame(out,columns=['id','subject','body','year','domain']);d.to_pickle('data/pol/sample.pkl');print(d.year.value_counts().sort_index().to_dict(),d.domain.nunique())
