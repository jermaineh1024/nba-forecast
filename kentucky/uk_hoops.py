"""Kentucky's basketball games: win chance, score, who is out, players, and the rest of the season."""
import sys,os,json,datetime as dt,re
import numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import norm
import hoops as hp
UK=96
def ml(v):
    try: return float(str(v).upper().replace('+','').replace('EVEN','100').replace('OFF',''))
    except Exception: return None
def be(a): return -a/(-a+100) if a<0 else 100/(a+100)
def odds(g,i):
    """DraftKings through ESPN's feed. spread is points the HOME team gives (negative) or gets"""
    for x in hp.js(f'https://sports.core.api.espn.com/v2/sports/basketball/leagues/{g}-college-basketball/events/{i}/competitions/{i}/odds?limit=30').get('items',[]):
        if str(x['provider']['id'])=='100':
            h,a=x.get('homeTeamOdds')or{},x.get('awayTeamOdds')or{}; r=dict(book='DraftKings',spread=x.get('spread'),total=x.get('overUnder'),hml=ml(h.get('moneyLine')),aml=ml(a.get('moneyLine'))); return r if any(r[k] is not None for k in ('spread','total','hml')) else None
def closing(g,i):
    """the last pregame spread of a finished game, as points the home team was favored by"""
    L=[x for x in hp.js(f'https://sports.core.api.espn.com/v2/sports/basketball/leagues/{g}-college-basketball/events/{i}/competitions/{i}/odds?limit=30').get('items',[]) if 'live' not in x['provider']['name'].lower() and x.get('spread') is not None]
    if not L: return None
    x=next((x for x in L if x['provider']['name'].lower().startswith(('draftkings','espn bet'))),L[0]); p=(((x.get('homeTeamOdds') or {}).get('close') or {}).get('pointSpread') or {}); v=None
    for k in ('alternateDisplayValue','american','displayValue'):
        if p.get(k) not in(None,''):
            try: v=float(str(p[k]).upper().replace('+','').replace('PK','0').replace('EVEN','0')); break
            except ValueError: pass
    return -(v if v is not None else float(x['spread']))
def past_gap(g,X,pre,teams,n=14):
    """how much higher sportsbooks have been on each team than this number, newest games counting most. tested on men's games only"""
    ids={}; own={}
    for t in teams:
        q=X.index[(X.tid_h==t)|(X.tid_a==t)][-n:]; own[t]=q; ids.update({int(X.game_id[i]):None for i in q})
    with ThreadPoolExecutor(8) as ex: ids=dict(zip(ids,ex.map(lambda i:closing(g,i),ids)))
    o={}; got=0
    for t in teams:
        v=[(ids[int(X.game_id[i])]-pre[i])*(1 if X.tid_h[i]==t else -1) if ids[int(X.game_id[i])] is not None else None for i in own[t]]; v=[x if x is not None and not(abs(x)>8 and abs(pre[i]+ids[int(X.game_id[i])])+8<abs(pre[i]-ids[int(X.game_id[i])])) else None for x,i in zip(v,own[t])]; z=[x for x in v if x is not None]; got+=len(z)
        if not z: o[t]=0.; continue
        w=.5**(np.arange(len(z))[::-1]/5.); o[t]=float((w*np.array(z)).sum()/w.sum()*len(z)/(len(z)+2))
    return o,got
def report(g):
    """the SEC's own availability report. returns {frozenset(teams): {'posted':..,'kind':..,'players':{team:{name:(status,chance)}}}}"""
    d=hp.js('https://app.hdintelligence.com/api/get-publish-public',json.dumps(dict(sport=hp.SET[g]['name'],organization='SEC',conference='SEC')),60); return d
def schedule(g,season):
    d=hp.js(f'{hp.E}/{g}-college-basketball/teams/{UK}/schedule?season={season}'); o=[]
    for e in d.get('events',[]):
        c=e['competitions'][0]; t={x['homeAway']:x for x in c['competitors']}; home=str(t['home']['team']['id'])==str(UK); me,op=(t['home'],t['away']) if home else (t['away'],t['home']); st=c['status']['type']; sc=lambda x:(x.get('score') or {}).get('value') if isinstance(x.get('score'),dict) else x.get('score'); rk=lambda x:(x.get('curatedRank') or {}).get('current',99)
        o.append(dict(id=int(e['id']),utc=e['date'],tbd=not c.get('timeValid',True),home=home,ntl=bool(c.get('neutralSite')),opp=op['team'].get('location') or op['team']['displayName'],oppid=int(op['team']['id']),rank=rk(me) if rk(me)<=25 else None,orank=rk(op) if rk(op)<=25 else None,state=st['state'],name=st.get('name'),us=sc(me),them=sc(op),tv=', '.join(b.get('media',{}).get('shortName','') for b in c.get('broadcasts',[])),note=(c.get('notes') or [{}])[0].get('headline',''),venue=(c.get('venue') or {}).get('fullName',''),period=c['status'].get('period'),post=(e.get('seasonType') or {}).get('name','')))
    return o,(d.get('team') or {}).get('recordSummary'),(d.get('team') or {}).get('standingSummary')
SDW=dict(mens=10.5,womens=11.35); NBSP='\u00a0'
def et(z):
    from zoneinfo import ZoneInfo; return dt.datetime.fromisoformat(z.replace('Z','+00:00')).astimezone(ZoneInfo('America/New_York'))
def read_report(d,home,away,day):
    """both teams' lists from the SEC report for this game, or None"""
    want={hp.key(home),hp.key(away)}
    for x in (d or {}).values():
        if not isinstance(x,dict) or (x.get('footer') or {}).get('date')!=day: continue
        T={hp.key(t.get('teamDisplayName') or t.get('teamName')):t for t in x.get('games',[])}
        if set(T)>=want:
            o={}
            for k,t in T.items():
                o[k]={}
                for r in t.get('rows',[]):
                    n=re.sub(r'^\s*#\d+\s*','',r.get('name','')).strip(); s=(r.get('status') or 'Available').strip().lower(); o[k][n]=(s,hp.CHANCE.get(s,1.))
            from zoneinfo import ZoneInfo
            try: z=dt.datetime.fromisoformat(f"{x.get('publishDate')}T{x.get('postedTime')}").replace(tzinfo=ZoneInfo('America/Chicago')).astimezone(ZoneInfo('America/New_York')).isoformat(timespec='minutes')
            except Exception: z=None
            return dict(kind=x.get('ReportType'),posted=z,teams=o)
    return None
def scorers(P,g,coef,tp,tpavg,mg,k,n=8):
    d=P[(P.tid==UK)&(P['min']>0)].sort_values('day',kind='stable'); o=[]
    for pid,q in d.groupby('pid'):
        if len(q)<4: continue
        sa,ma=q.pts.mean(),q['min'].mean(); l5=q.pts.tail(5).mean(); l10=q.pts.tail(10).mean(); m5=q['min'].tail(5).mean()
        if ma<12 or k.loc[pid,'w10']<=0: continue
        rt=float(np.clip(tp/tpavg,.6,1.5)); c=coef['coef']; p=c['sa']*sa+c['l5']*l5+c['l10']*l10+c['tm']*sa*(rt-1)+c['rm']*sa*(m5/ma-1)+c['bl']*sa*max(0.,abs(mg)-10)/20+c['one']; o.append(dict(name=q.name.iloc[-1] if False else q['name'].iloc[-1],pts=round(float(p),1),avg=round(float(sa),1),l5=round(float(l5),1),mpg=round(float(ma),1),reb=round(float(q.reb.mean()),1),ast=round(float(q.ast.mean()),1),gp=int(len(q))))
    return sorted(o,key=lambda r:-r['pts'])[:n]
def run(g,today,stdir,dl,asof=None,near=4):
    """today: date. returns everything the page needs for one team"""
    cfg=hp.SET[g]; season=today.year+1 if today.month>=9 else today.year; st=hp.load_state(f'{stdir}/state_{g}.npz')
    while st['season']<season: st=hp.advance(st,g,dl)
    f=hp.fetch(g,season,dl); st['conf']=hp.confs(f['sched']); X=hp.games(f['team'],f['sched']); lastf=X.day.max().date(); extra=hp.topup(g,lastf,today-dt.timedelta(1)); X=hp.games(f['team'],f['sched'],extra); X=X[X.day.values<np.datetime64(today)].reset_index(drop=True); X['ot']=(hp.num(X.per)-(2 if g=='mens' else 4)).clip(lower=0).fillna(0); P=hp.players(f['player'],season); P=P[P.day.values<np.datetime64(today)]
    if today.month>=9 and len(X):   # early in a season, Division I is last season's list
        pass
    else: n=pd.concat([X.tid_h,X.tid_a]).value_counts(); st['D1']=set(st['D1'])|{int(t) for t,k in n.items() if k>=12 and int(t) in st['conf']}
    pr,now,_=hp.rate(X,st,P,cfg,today); pt,tt,_=hp.totals(X,st,cfg,today); R=now['rating']; H=now['H']; S,rec,stand=schedule(g,season)
    if not S: raise RuntimeError('ESPN gave no schedule')
    D1=[t for t in R if t in st['D1']]; order=sorted(D1,key=lambda t:-R[t]); mean=np.mean([R[t] for t in D1]); up=[e for e in S if e['state']=='pre' and e['name'] not in('STATUS_CANCELED','STATUS_POSTPONED')]; opp={e['oppid'] for e in up}; fl=hp.floor(st,P,[UK]+[t for t in opp if (P.tid==t).any()],today); rep=None; out=[]
    last_day={}
    for t,d in zip(np.r_[X.tid_h,X.tid_a],np.r_[X.day.values,X.day.values]): last_day[int(t)]=max(last_day.get(int(t),d),d)
    gaps={}; got=0
    if cfg['past']:
        L=pd.concat([X[['day','tid_h']].rename(columns={'tid_h':'t'}),X[['day','tid_a']].rename(columns={'tid_a':'t'})]).sort_values(['t','day'],kind='stable'); two=(L.groupby('t').day.diff().dt.days<=1).astype(float).to_frame('b').assign(t=L.t); H2=two.groupby([two.index,'t']).b.max(); b2=np.array([H2.get((i,h),0.)-H2.get((i,a),0.) for i,h,a in zip(X.index,X.tid_h,X.tid_a)]); ed={int(t):hp.home_edge(st,int(t)) for t in X.tid_h.unique()}; pre=pr+cfg['he']*X.tid_h.map(ed).values*(1-X.neutral.values)+cfg['b2b']*b2; pre=pre*(1+.05*(np.abs(pre)>15)); gaps,got=past_gap(g,X,pre,[UK]+sorted(opp))
    u=X[(X.tid_h==UK)|(X.tid_a==UK)].index; hm=X.tid_h[u].values==UK; tpavg=float(np.mean((pt[u]+np.where(hm,1,-1)*pr[u])/2)) if len(u) else 70.; eU=hp.home_edge(st,UK); coef=json.load(open(f'{stdir}/players_coef.json'))[g]; lastd={UK:X.day[u].max() if len(u) else None}
    for e in up:
        w=et(e['utc']); day=w.date() if not e['tbd'] else (dt.datetime.fromisoformat(e['utc'].replace('Z','+00:00'))-dt.timedelta(hours=5)).date(); o=e['oppid']; soon=(day-today).days<=near; rr=R.get(o); 
        if rr is None: rr=-22.
        r=None; dU=dO=0.; whoU=whoO=[]; src='who played last game'
        if soon:
            if st['conf'].get(o)==23:
                if rep is None: rep=report(g)
                r=read_report(rep,'Kentucky',e['opp'],f'{day:%Y-%m-%d}')
            ok=hp.key(e['opp']); s=1. if r else .8; dU,whoU=hp.lineup(fl[UK],r['teams'][hp.key('Kentucky')] if r else None); dU*=s
            if o in fl: dO,whoO=hp.lineup(fl[o],r['teams'][ok] if r else None); dO*=s
        loc=0. if e['ntl'] else 1.; sg=1. if e['home'] else -1.; b=R[UK]-rr+sg*H*loc; own=b+cfg['av']*(dU-dO)+cfg['he']*loc*(eU if e['home'] else -hp.home_edge(st,o)); night=lambda t,home_uk=False:float(t in last_day and (np.datetime64(day)-last_day[t])/hp.day1==1) if not home_uk else float(any(x['state']!='pre' and 0<(day-et(x['utc']).date()).days<=1 for x in S) or any(x['state']=='pre' and (day-et(x['utc']).date()).days==1 for x in S)); own+=cfg['b2b']*(night(UK,True)-night(o)); own=own*(1.05 if abs(own)>15 else 1.); bk=cfg['past']*(gaps.get(UK,0.)-gaps.get(o,0.)); own+=bk; T=tt['base']+tt['rating'].get(UK,0.)+tt['rating'].get(o,0.); q=dict(id=e['id'],day=f'{day:%Y-%m-%d}',time=None if e['tbd'] else w.strftime('%-I:%M %p'),tip=None if e['tbd'] else w.isoformat(timespec='seconds'),opp=e['opp'],oppid=o,home=e['home'],ntl=e['ntl'],rank=e['rank'],orank=e['orank'],tv=e['tv'],venue=e['venue'],note=e['note'],conf=st['conf'].get(o)==23 and 'Tournament' not in (e['note'] or ''),own=round(own,1),own_t=round(T,1),line=None,parts=dict(rating=round(R[UK]-rr,1),site=round(sg*H*loc+cfg['he']*loc*(eU if e['home'] else -hp.home_edge(st,o)),1),out=round(cfg['av']*(dU-dO),1),books=round(bk,1)))
        m,t=own,T; sd=hp.SET[g]['sd']; sd=10.25 if g=='mens' else 11.27
        if soon:
            L=odds(g,e['id'])
            if L and L['spread'] is not None:
                k=X.day.min(); dn=(today-k.date()).days; wl=cfg['wline'] if dn>45 else cfg['wearly']; lm=-float(L['spread'])*sg; m=wl*own+(1-wl)*lm; sd=SDW[g]; q['line']=dict(book=L['book'],uk=round(-lm,1),total=L['total'],ukml=L['hml'] if e['home'] else L['aml'],opml=L['aml'] if e['home'] else L['hml'])
            if L and L['total']: t=cfg['wtot']*T+(1-cfg['wtot'])*float(L['total'])
            q['out_uk']=whoU; q['out_opp']=whoO; q['report']=dict(kind=r['kind'],posted=r['posted']) if r else None; q['players']=scorers(P,g,coef,(T+own)/2,tpavg,own,fl[UK])
        win=float(norm.cdf(m/sd)); mm=int(round(abs(m))) or 1; mm=mm if m>=0 else -mm; tt_=int(round(t)); tt_+= (tt_-mm)%2; q.update(margin=round(m,1),win=round(win,4),total=round(t,1),us=(tt_+mm)//2,them=(tt_-mm)//2); out.append(q)
    done=[dict(id=e['id'],day=f"{et(e['utc']).date():%Y-%m-%d}",opp=e['opp'],home=e['home'],ntl=e['ntl'],orank=e['orank'],us=int(e['us']),them=int(e['them']),ot=max(0,(e['period'] or 0)-(2 if g=='mens' else 4))) for e in S if e['state']=='post' and e['us'] is not None and e['name']=='STATUS_FINAL']; pre={int(i):(float(p)*(1 if h else -1),float(t)) for i,p,h,t in zip(X.game_id[u],pr[u],hm,pt[u])}
    for d in done: d['said']=round(pre[d['id']][0],1) if d['id'] in pre else None
    cw=sum(q['win'] if q['line'] is None else q['win'] for q in out); sec=[q for q in out if q['conf']]; name={}
    for a,b in ((X.tid_h,X.name_h),(X.tid_a,X.name_a)): name.update({int(i):n for i,n in zip(a,b)})
    W=sum(d['us']>d['them'] for d in done); Lz=len(done)-W
    return dict(team=cfg['name'],season=season,asof=str(X.day.max())[:10],files=str(lastf),record=rec,standing=stand,w=W,l=Lz,rating=round(R[UK]-mean,1),place=order.index(UK)+1,of=len(D1),near=[(i+1,name.get(t),round(R[t]-mean,1)) for i,t in enumerate(order[:12])],home=round(H+cfg['he']*eU,1),games=out,done=done,lines_read=got,project=dict(w=round(W+cw,1),l=round(Lz+len(out)-cw,1),left=len(out),secw=round(sum(q['win'] for q in sec),1),secl=round(len(sec)-sum(q['win'] for q in sec),1)),coef=dict(miss=coef['miss'],miss_avg=coef['miss_avg'],n=coef['n']))
