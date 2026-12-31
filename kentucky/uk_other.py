"""Kentucky's other teams. Ratings for football, baseball, softball, volleyball, soccer and gymnastics, and every team's schedule from the school's own site."""
import json,os,re,html,datetime as dt,subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np,scipy.linalg as sl
from scipy.stats import norm
import hoops as hp
S='https://site.api.espn.com/apis/site/v2/sports/'
SP={'baseball':dict(path='baseball/college-baseball',uk='82',start=(2,10),end=(6,28),cal=True),'softball':dict(path='baseball/college-softball',uk='494',start=(2,4),end=(6,10),cal=True),'volleyball':dict(path='volleyball/womens-college-volleyball',uk='96',start=(8,18),end=(12,22),cal=False),'wsoc':dict(path='soccer/usa.ncaa.w.1',uk='20427',start=(8,8),end=(12,14),cal=False),'msoc':dict(path='soccer/usa.ncaa.m.1',uk='5703',start=(8,16),end=(12,18),cal=False),'football':dict(path='football/college-football',uk='96',start=(8,22),end=(1,22),cal=False)}
def yr(sp,d):
    """the season a date belongs to, or the next one to be played"""
    c=SP[sp]
    if c['cal']: return d.year if (d.month,d.day)<=(7,1) else d.year+1
    return d.year if d.month>=(2 if sp!='football' else 2) else d.year-1
def span(sp,y):
    c=SP[sp]; a=dt.date(y,*c['start']); b=dt.date(y+(1 if c['end'][0]<c['start'][0] else 0),*c['end']); return a,b
def day_games(sp,d,cache):
    f=f'{cache}/{sp}_{d:%Y%m%d}.json'
    if os.path.exists(f): return json.load(open(f))
    j=hp.js(f"{S}{SP[sp]['path']}/scoreboard?dates={d:%Y%m%d}&limit=300"+('&groups=80' if sp=='football' else ''))
    if 'events' not in j: return None
    o=[]
    for e in j['events']:
        c=(e.get('competitions') or [None])[0]
        if not c or not c['status']['type'].get('completed') or c['status']['type'].get('name') in('STATUS_POSTPONED','STATUS_CANCELED','STATUS_FORFEIT'): continue
        t={x['homeAway']:x for x in c['competitors']}
        if len(t)<2: continue
        g=lambda x:x.get('score') if not isinstance(x.get('score'),dict) else x['score'].get('displayValue')
        try: h,a=float(g(t['home'])),float(g(t['away']))
        except Exception: continue
        so=t['home'].get('shootoutScore') is not None and t['away'].get('shootoutScore') is not None
        o.append([int(e['id']),f'{d:%Y-%m-%d}',str(t['home']['team']['id']),str(t['away']['team']['id']),h,a,int(bool(c.get('neutralSite'))),int(so),t['home']['team'].get('location') or '',t['away']['team'].get('location') or ''])
    if d<dt.date.today()-dt.timedelta(1): json.dump(o,open(f,'w'))
    return o
def season_games(sp,y,until,cache):
    a,b=span(sp,y); b=min(b,until); D=[a+dt.timedelta(i) for i in range((b-a).days+1)]; os.makedirs(cache,exist_ok=True)
    with ThreadPoolExecutor(8) as ex: R=list(ex.map(lambda d:day_games(sp,d,cache),D))
    bad=sum(r is None for r in R); seen={}; 
    for r in R:
        for g in r or []: seen[g[0]]=g
    return sorted(seen.values(),key=lambda g:(g[1],g[0])),bad
def tr(sp,m,so):
    m=np.asarray(m,float)
    if sp in('baseball','softball'): return np.sign(m)*np.minimum(np.abs(m),8)**.75
    if sp in('wsoc','msoc'): return np.where(np.asarray(so)>0,0.,m)
    return m
def rate(sp,G,c,last,today):
    """rating of every team as of today. last: last season's final ratings"""
    T=sorted({g[2] for g in G}|{g[3] for g in G}|set(last)); ix={t:i for i,t in enumerate(T)}; n=len(T); r0=np.array([c['b1']*last[t] if t in last else c['new'] for t in T]); lv=np.r_[np.full(n,c['lam']),c['lamH']]; A=np.zeros((n+1,n+1)); b=np.zeros(n+1)
    if G:
        y=tr(sp,[g[4]-g[5] for g in G],[g[7] for g in G]); w=.5**(np.array([(today-dt.date.fromisoformat(g[1])).days for g in G])/c['hl'])
        for g,v,k in zip(G,y,w):
            q=((ix[g[2]],1.),(ix[g[3]],-1.),(n,1.-g[6]))
            for i,ci in q:
                b[i]+=k*ci*v
                for j,cj in q: A[i,j]+=k*ci*cj
    A[np.diag_indices(n+1)]+=lv; x=sl.solve(A,b+lv*np.r_[r0,c['H']],assume_a='pos'); return {t:float(x[i]) for t,i in ix.items()},float(x[n])
def final(sp,G,c,last):
    T=sorted({g[2] for g in G}|{g[3] for g in G}); ix={t:i for i,t in enumerate(T)}; n=len(T); r0=np.array([c['b1']*last[t] if t in last else c['new'] for t in T]); X=np.zeros((n,n)); v=np.zeros(n); y=tr(sp,[g[4]-g[5] for g in G],[g[7] for g in G])
    for g,m in zip(G,y): h,a=ix[g[2]],ix[g[3]]; z=m-c['H']*(1-g[6]); X[h,h]+=1; X[a,a]+=1; X[h,a]-=1; X[a,h]-=1; v[h]+=z; v[a]-=z
    X[np.diag_indices(n)]+=3.; f=sl.solve(X,v+3.*r0,assume_a='pos'); f-=f.mean(); return {t:float(f[i]) for t,i in ix.items()}
def chance(sp,c,p):
    """win and tie chance from the rating gap"""
    if sp=='football': return float(norm.cdf(p/c['sd'])),0.
    if sp in('wsoc','msoc'): W=1/(1+np.exp(-(c['k']*p-c['cut']))); L=1/(1+np.exp(-(-c['k']*p-c['cut']))); return float(W),float(max(0.,1-W-L))
    return float(1/(1+np.exp(-c['k']*p))),0.
def et(z):
    from zoneinfo import ZoneInfo; return dt.datetime.fromisoformat(z.replace('Z','+00:00')).astimezone(ZoneInfo('America/New_York'))
def upcoming(sp,y):
    d=hp.js(f"{S}{SP[sp]['path']}/teams/{SP[sp]['uk']}/schedule?season={y}"); o=[]
    for e in d.get('events',[]):
        c=e['competitions'][0]
        if c['status']['type'].get('state')!='pre': continue
        t={x['homeAway']:x for x in c['competitors']}; home=str(t['home']['team']['id'])==SP[sp]['uk']; op=t['away'] if home else t['home']; w=et(e['date']); tb=not c.get('timeValid',True) or 'TBD' in c['status']['type'].get('shortDetail',''); d_=w.date() if not tb else (dt.datetime.fromisoformat(e['date'].replace('Z','+00:00'))-dt.timedelta(hours=5)).date(); o.append(dict(id=int(e['id']),day=f'{d_:%Y-%m-%d}',time=None if tb else w.strftime('%-I:%M %p'),tip=None if tb else w.isoformat(timespec='seconds'),opp=op['team'].get('location') or op['team'].get('displayName'),oppid=str(op['team']['id']),home=home,ntl=bool(c.get('neutralSite')),tv=', '.join(b.get('media',{}).get('shortName','') for b in c.get('broadcasts',[]))))
    return sorted(o,key=lambda g:(g['day'],g['id']))
def sport(sp,today,state,cache,near=6):
    """next few games with a chance for each, for a sport ESPN carries"""
    c=dict(state[sp]); y=yr(sp,today); last=c['last']; L=c['season']
    while L<y-1: G,_=season_games(sp,L+1,span(sp,L+1)[1],cache); last=final(sp,G,c,last) if len(G)>200 else last; L+=1
    a,b=span(sp,y); G,bad=season_games(sp,y,today-dt.timedelta(1),cache) if today>a else ([],0); R,H=rate(sp,G,c,last,today); up=upcoming(sp,y); nm=dict(c.get('name',{})); u=SP[sp]['uk']
    for g in G: nm[g[2]]=g[8]; nm[g[3]]=g[9]
    played=sum(u in(g[2],g[3]) for g in G); real=[t for t in R if t in last or sum(t in(g[2],g[3]) for g in G)>=8]; order=sorted(real,key=lambda t:-R[t]); out=[]
    for q in up:
        if (dt.date.fromisoformat(q['day'])-today).days<-1: continue
        p=R.get(u,0.)-R.get(q['oppid'],c['new'])+(0. if q['ntl'] else (H if q['home'] else -H)); w,t=chance(sp,c,p); q.update(win=round(w,4),tie=round(t,4) if t else None,early=played<8); 
        if sp=='football':
            q['own']=round(p,1); m=p; L=line(q) if (dt.date.fromisoformat(q['day'])-today).days<=8 else None
            if L is not None: m=.1*p+.9*L; q['line']=dict(book='DraftKings',uk=round(-L,1)); q['win']=round(float(norm.cdf(m/15.3)),4)   # the closing line has been much closer than any rating of mine in college football
            q['margin']=round(m,1)
        out.append(q)
    return dict(sport=sp,season=y,place=order.index(u)+1 if u in order else None,of=len(order),played=played,games=out[:near],left=len(out),bad=bad,through=G[-1][1] if G else None,test=c['test'])
def line(q):
    '''DraftKings' spread for a football game, as points Kentucky is favored by'''
    i=q['id']
    for x in hp.js(f'https://sports.core.api.espn.com/v2/sports/football/leagues/college-football/events/{i}/competitions/{i}/odds?limit=30').get('items',[]):
        if str(x['provider']['id'])=='100' and x.get('spread') is not None: return -float(x['spread'])*(1 if q['home'] else -1)
    return None
def gym(today,st):
    """Kentucky's coming gymnastics meets against one other team"""
    y=today.year+1 if today.month>=7 else today.year; B='https://www.roadtonationals.com/api/women/dashboard/'; T={}
    def read(t):
        o=[]; 
        for m in (hp.js(f'{B}{y}/{t}',t=30) or {}).get('meets') or []:
            try: d=dt.datetime.strptime(m['meet_date'],'%a, %b-%d-%Y').date()
            except Exception: continue
            o.append(dict(day=d,s=float(m['team_score']) if m.get('team_score') else None,h=m['home']=='H',opp=m.get('opponent'),desc=(m.get('meet_desc') or '').strip()))
        return o
    ids={v:k for k,v in st['name'].items()}; me=read('33'); nxt=[m for m in me if m['day']>=today and m['s'] is None and m['opp'] and isinstance(m['opp'],str)]; out=[]; done=[m for m in me if m['s']]
    def val(t,ms):
        a=b=0.
        for m in ms:
            if m['s'] and m['day']<today: k=.5**((today-m['day']).days/st['hl']); wk=str(min(15,(m['day']-dt.date(y,1,1)).days//7)); a+=k*(m['s']-st['mean']-st['week'].get(wk,0.)-st['home']*m['h']); b+=k
        return (st['lam']*st['carry']*st['last'].get(t,-.8)+a)/(st['lam']+b)
    k=val('33',me)
    for m in nxt[:4]:
        one=',' not in m['opp']; q=dict(day=f"{m['day']:%Y-%m-%d}",opp=m['opp'],home=m['h'],desc=m['desc'],ntl=not m['h'] and bool(m['desc']))
        if one and m['opp'] in ids: om=read(ids[m['opp']]); o=val(ids[m['opp']],om); g=k-o+(st['home'] if m['h'] else -st['home']); e=min(len(done),sum(x['s'] is not None for x in om))<2; q.update(win=round(float(norm.cdf(g/(st['sd_early'] if e else st['sd']))),4),gap=round(g,2),early=e)
        out.append(q)
    return dict(season=y,games=out,scores=[(f"{m['day']:%Y-%m-%d}",m['s']) for m in done],test=st['test'])
TEAMS=[('mbball',"Men's basketball"),('wbball',"Women's basketball"),('football','Football'),('wvball','Volleyball'),('baseball','Baseball'),('softball','Softball'),('wgym','Gymnastics'),('msoc',"Men's soccer"),('wsoc',"Women's soccer"),('rifle','Rifle'),('swimming','Swimming and diving'),('track','Track and field'),('cross','Cross country'),('mten',"Men's tennis"),('wten',"Women's tennis"),('mgolf',"Men's golf"),('wgolf',"Women's golf"),('stunt','STUNT'),('cheerleading','Cheerleading'),('dance','Dance')]
MON={m:i+1 for i,m in enumerate('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())}; DOW='Mon Tue Wed Thu Fri Sat Sun'.split()
def clean(x): return re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>',' ',x or ''))).strip()
def school(code,today,page=None):
    """one team's schedule page on ukathletics.com"""
    s=page if page is not None else hp.curl(f'https://ukathletics.com/sports/{code}/schedule/'); i=s.find('schedule__grid'); ttl=re.search(r'<title>(.*?)</title>',s,re.S); o=[]
    if not s or not ttl: return None
    if i<0: return []
    for b in re.split(r'<div class="schedule__item schedule-item',s[i:])[1:]:
        d=re.search(r'<time>\s*<span>\s*(\w+)\.?\s*</span>\s*<span>\s*(\w+)\.?\s+(\d+)',b)
        if not d or d.group(2)[:3] not in MON: continue
        m,n=MON[d.group(2)[:3]],int(d.group(3)); day=None
        for y in (today.year,today.year+1,today.year-1):
            try: x=dt.date(y,m,n)
            except ValueError: continue
            if DOW[x.weekday()]==d.group(1)[:3]: day=x; break
        if not day: continue
        rk=re.findall(r'class="ranking">\s*#?\s*([\w-]+)\s*<|class="(prefix)">',b); pre=clean((re.search(r'class="prefix">(.*?)</span>',b,re.S) or [None,''])[1]); before=b[:b.find('class="prefix"')] if 'class="prefix"' in b else ''; after=b[b.find('class="prefix"'):] if 'class="prefix"' in b else b; r1=re.search(r'class="ranking">\s*#?\s*([\d]+)',before); r2=re.search(r'class="ranking">\s*#?\s*([\d]+)',after); nm=clean((re.search(r'<h3>(.*?)</h3>',b,re.S) or [None,''])[1]); pl=clean((re.search(r'schedule-item__team">.*?<p>(.*?)</p>',b,re.S) or [None,''])[1]); rs=clean((re.search(r'schedule-item__result">(.*?)</span>\s*</?(?:div|/)',b,re.S) or re.search(r'schedule-item__result">(.*?)</span>',b,re.S) or [None,''])[1]); pr=[clean(x) for x in re.findall(r'promo-title">(.*?)</span>',b,re.S)]; ex='(EXH)' in nm; w=re.match(r'^(W|L|T)\b[ ,]*(.*)$',rs); tm=bool(re.match(r'^(\d{1,2}:\d\d\s*[ap]m|TBA|TBD|All Day|Noon)\b',rs,re.I))
        o.append(dict(day=f'{day:%Y-%m-%d}',opp=re.sub(r'\s*\(EXH\)','',nm),at=pre.startswith('at'),place=pl,rank=int(r1.group(1)) if r1 else None,orank=int(r2.group(1)) if r2 else None,exh=ex,res=w.group(1) if w else None,score=(w.group(2) if w else '' if tm else rs),time=rs if tm else None,note=pr[0] if pr else ''))
    return o
