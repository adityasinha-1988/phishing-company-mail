"""Newsletters: 110 pages per year 2013-2026, one per sender account, fetched from Common Crawl by byte range."""
import gzip,io,re,requests,pandas as pd,concurrent.futures as cf
from bs4 import BeautifulSoup
m=pd.read_csv('data/nl/mail-benchmark-ia202612-v1/data/release/manifest_v1.csv.gz',low_memory=False);m=m[m.usable.astype(str)=='True'].drop_duplicates('account_hash')
print(m.capture_year.value_counts().sort_index().to_dict(),m.year_clue_year.notna().mean())
s=m.groupby('capture_year').sample(frac=1,random_state=0).groupby('capture_year').head(110)
def get(r):
    try:
        x=requests.get('https://data.commoncrawl.org/'+r.warc_filename,headers={'Range':f'bytes={r.warc_offset}-{r.warc_offset+r.warc_length-1}'},timeout=60)
        if x.status_code!=206:return
        h=gzip.decompress(x.content).split(b'\r\n\r\n',2)[2];b=BeautifulSoup(h,'html.parser');[t.decompose() for t in b(['script','style','noscript'])]
        for t in b.find_all(style=re.compile(r'display:\s*none',re.I)):
            if not t.decomposed:t.decompose()
        ti=b.title.get_text(' ',strip=True) if b.title else ''
        if b.title:b.title.decompose()
        return dict(year=int(r.capture_year),clue=r.year_clue_year,esp=r.family,subject=ti,body=b.get_text(' ',strip=True),g=r.account_hash)
    except Exception as e:return
with cf.ThreadPoolExecutor(6) as p:o=[x for x in p.map(get,s.itertuples()) if x]
d=pd.DataFrame(o);d.to_pickle('data/nl/pages.pkl');print(len(s),len(d),d.year.value_counts().sort_index().to_dict())
