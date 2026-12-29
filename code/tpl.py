"""Extract user-facing English text of production transactional templates, plus real phishing from Phishing Pot."""
import subprocess,re,html,os,random,email,sys,pandas as pd
from email import policy
from bs4 import BeautifulSoup
B='data/tpl/'
S={'ActiveCampaign/postmark-templates':r'templates/.*content\.(html|txt)$|templates.*\.(html|txt)$','mailgun/transactional-email-templates':r'templates/.*\.html$','sendwithus/templates':r'templates/.*\.html$','leemunroe/responsive-html-email-template':r'^email\.html$',
'magento/magento2':r'view/(frontend|adminhtml)/email/.*\.html$','woocommerce/woocommerce':r'templates/emails/(?!plain|block|email-(styles|addresses|footer|header|order|customer-details|downloads|mobile)).*\.php$','PrestaShop/PrestaShop':r'mails/themes/modern/(core|modules)/.*\.twig$',
'bitwarden/server':r'MailTemplates/Handlebars/.*\.html\.hbs$','zulip/zulip':r'^templates/zerver/emails/.*\.(html|txt)$','getsentry/sentry':r'templates/sentry/emails/.*\.(html|txt)$','supabase/supabase':r'templates?/.*\.html$|email.*\.html$','dani-garcia/vaultwarden':r'static/templates/email/.*\.hbs$',
'ory/kratos':r'courier/template/.*body.*\.gotmpl$','odoo/odoo':r'^addons/[^/]+/data/.*mail_template.*\.xml$','gitlabhq/gitlabhq':r'^app/views/(notify|devise/mailer)/.*\.(erb|haml)$','saleor/saleor':r'default_email_templates/.*\.html$','documenso/documenso':r'^packages/email/template-components/.*\.tsx$','calcom/cal.com':r'^packages/emails/src/templates/.*\.tsx$','goauthentik/authentik':r'templates/email/.*\.(html|txt)$','bagisto/bagisto':r'resources/views/emails/.*\.php$'}
def fill(v):
    v=v.lower()
    for k,t in((r'url|link|href',' '),(r'name|user|customer|recipient','Alex'),(r'date|time|expir|day','May 0'),(r'price|total|amount|tax|balance','$0'),(r'code|token|otp|number|id\b|increment','000000'),(r'e?mail',' ')):
        if re.search(k,v):return t
    return 'Acme'
def txt(s,ext):
    s=re.sub(r'<!--.*?-->|\{#.*?#\}|\{\{!--.*?--\}\}|<\?php\s*/\*.*?\*/|/\*.*?\*/','',s,flags=re.S)
    s=re.sub(r'''\{\{\s*trans\s+"((?:[^"\\]|\\.)*)"[^}]*\}\}''',r'\1',s,flags=re.S)
    s=re.sub(r'''\{\{\s*'((?:[^'\\]|\\.)*)'\s*\|\s*trans.*?\}\}''',r'\1',s,flags=re.S)
    s=re.sub(r'''<\?php.*?\?>|<\?=.*?\?>|<%.*?%>|@lang\([^)]*\)''',lambda m:' '.join(re.findall(r'''(?:__|_e|_x|esc_html__|esc_html_e|esc_html_x|s_|_|wp_kses_post)\(\s*(?:s_)?['"]((?:[^'"\\]|\\.)*)['"]''',m.group(0))),s,flags=re.S)
    s=re.sub(r'%\d?\$?s|%\{\w+\}|%\w+',lambda m:fill(m.group(0)),s)
    s=re.sub(r'\{%-?.*?-?%\}',' ',s,flags=re.S);s=re.sub(r'\{\{-?\s*[#/^>].*?\}\}|\{\{-?\s*(if|else|end|range|define|template|block|var template|inlinecss|layout|depend|/)\b.*?\}\}',' ',s,flags=re.S)
    s=re.sub(r'\{\{\{?(.*?)\}?\}\}|\$\{(.*?)\}',lambda m:fill(m.group(1) or m.group(2) or ''),s,flags=re.S)
    if ext=='tsx':
        s=' '.join(x for x in re.findall(r'>([^<>{}]{3,})<',s) if ' ' in x.strip() and not re.search(r'[;=()]|=>',x));return re.sub(r'\s+',' ',html.unescape(s))
    if ext!='txt':
        b=BeautifulSoup(s,'html.parser');[t.decompose() for t in b(['script','style','head','title'])];s=b.get_text(' ')
    return re.sub(r'\s+',' ',html.unescape(s)).strip()
out=[]
for r,p in S.items():
    d=B+r.replace('/','__');F=[f for f in subprocess.run(['git','-C',d,'ls-tree','-r','--name-only','HEAD'],capture_output=True,text=True).stdout.split('\n') if re.search(p,f) and not re.search(r'(^|/)(tests?|spec|i18n)/',f)][:400]
    if not F:print(r,'no files');continue
    subprocess.run(['git','-C',d,'-c','core.hooksPath=/dev/null','checkout','-q','HEAD','--pathspec-from-file=-'],input='\n'.join(F),text=True,timeout=170,capture_output=True)
    for f in F:
        try:s=open(d+'/'+f,errors='ignore').read()
        except OSError:continue
        if 'odoo' in r:
            for m in re.finditer(r'<field name="body_html"[^>]*>(.*?)</field>',s,re.S):
                q=re.sub(r'<t\s[^>]*t-out="([^"]*)"[^>]*>(.*?)</t>|<t\s[^>]*t-out="([^"]*)"[^>]*/>',lambda k:(k.group(2) or '').strip() or fill(k.group(1) or k.group(3) or ''),m.group(1),flags=re.S);out.append((r,f,txt(q,'html')))
        elif f.endswith('.haml'):continue
        else:out.append((r,f,txt(s,f.rsplit('.',1)[-1])))
EN=set('the and to of you is in for this that we your are with on has been'.split());en=lambda t:sum(w in EN for w in t.lower().split()[:150])/max(1,len(t.split()[:150]))>.12
t=pd.DataFrame(out,columns=['g','file','body']);t=t[(t.body.str.split().str.len().between(12,500))&t.body.map(en)&~t.body.str.contains(r'[{}]|=>|\$\w+->|t-if',regex=True)].copy()
t['k']=t.body.str.lower().str.replace(r'[^a-z ]','',regex=True).str[:160];t=t.drop_duplicates('k');t.to_pickle('data/tpl/templates.pkl')
print(t.g.value_counts().to_string());random.seed(1)
for i in t.sample(12,random_state=2).itertuples():print('*',i.g,'|',i.body[:230])
d=B+'rf-peixoto__phishing_pot';F=[f for f in subprocess.run(['git','-C',d,'ls-tree','-r','--name-only','HEAD'],capture_output=True,text=True).stdout.split('\n') if f.endswith('.eml')];F=random.sample(F,3500)
subprocess.run(['git','-C',d,'-c','core.hooksPath=/dev/null','checkout','-q','HEAD','--pathspec-from-file=-'],input='\n'.join(F),text=True,timeout=250,capture_output=True);o=[]
for f in F:
    try:
        m=email.message_from_bytes(open(d+'/'+f,'rb').read(),policy=policy.default);b=m.get_body(('html','plain'));c=b.get_content();
        if b.get_content_subtype()=='html':
            z=BeautifulSoup(c,'html.parser');[q.decompose() for q in z(['script','style','head','title'])];c=z.get_text(' ')
        y=re.search(r'20[12]\d',str(m['date'] or ''));o.append((f,str(m['subject'] or ''),re.sub(r'\s+',' ',c).strip(),int(y.group(0)) if y else None))
    except Exception:pass
q=pd.DataFrame(o,columns=['file','subject','body','year']);q=q[q.body.str.split().str.len().between(12,600)&q.body.map(en)];q['k']=q.body.str.lower().str.replace(r'[^a-z ]','',regex=True).str[:160];q=q.drop_duplicates('k');q.to_pickle('data/tpl/pot.pkl')
print('phish parsed',len(o),'english unique',len(q),q.year.value_counts().sort_index().to_dict());print(q.subject.sample(25,random_state=0).str[:60].tolist())
print(open(d+'/LICENSE').read()[:200] if os.path.exists(d+'/LICENSE') else subprocess.run(['git','-C',d,'show','HEAD:LICENSE'],capture_output=True,text=True).stdout[:200])
