"""Kentucky basketball number, men and women. One daily rating for all of Division I.
Tested Dec 31, 2026: settings frozen on games through 2023, judged once on 38,609 games from 2024 to Dec 29, 2026."""
import json,os,subprocess,datetime as dt
import numpy as np,pandas as pd,scipy.linalg as sl
from scipy.stats import norm
STAT=['pts','mfg','mft','tpm','orb','drb','ast','stl','blk','to','pf']; FE=STAT+['mpg']; COL=['R1','R2','R4','ret','old','exp','newR4','newR1','Rp']+FE
SET=dict(mens=dict(lam=4.,lamc=20.,av=1.3,sd=10.7,wline=.30,wearly=0.,wtot=.05,b2b=-1.4,he=.9,luck=.35,tluck=.3,past=.64,name="Men's Basketball",p='mbb'),womens=dict(lam=3.5,lamc=15.,av=1.,sd=11.4,wline=.50,wearly=.50,wtot=.50,b2b=0.,he=0.,luck=.35,tluck=0.,past=0.,name="Women's Basketball",p='wbb'))
CHANCE={'out':0.,'doubtful':.07,'questionable':.58,'game time decision':.58,'probable':.93,'available':1.}   # NBA rates, no college test exists
B='https://github.com/sportsdataverse/sportsdataverse-data/releases/download'; E='https://site.api.espn.com/apis/site/v2/sports/basketball'
num=lambda s:pd.to_numeric(s,errors='coerce'); day1=np.timedelta64(1,'D')
def curl(u,out=None,data=None,t=60):
    a=['curl','-s','-L','--compressed','--max-time',str(t),'-A','Mozilla/5.0']+(['-H','Content-Type: application/json','--data',data] if data else [])
    for k in range(3):
        r=subprocess.run(a+(['-o',out,'-w','%{http_code}',u] if out else [u]),capture_output=True); 
        if out and r.returncode==0 and r.stdout.decode()=='200' and os.path.getsize(out)>5000: return True
        if not out and r.returncode==0 and r.stdout: return r.stdout.decode('utf-8','replace')
    return False if out else ''
def js(u,data=None,t=60):
    try: return json.loads(curl(u,None,data,t))
    except Exception: return {}
def fetch(g,s,d,old_ok=False):
    os.makedirs(d,exist_ok=True); p=SET[g]['p']; f={}
    for k,u in dict(team=f'espn_{g}_college_basketball_team_boxscores/team_box_{s}.parquet',player=f'espn_{g}_college_basketball_player_boxscores/player_box_{s}.parquet',sched=f'espn_{g}_college_basketball_schedules/{p}_schedule_{s}.parquet').items():
        f[k]=f'{d}/{g}_{k}_{s}.parquet'
        if not(old_ok and os.path.exists(f[k])) and not curl(f'{B}/{u}',f[k],t=120): raise SystemExit(f'MISSING FILE {u}')
    return {k:pd.read_parquet(v) for k,v in f.items()}
def games(team,sched,extra=()):
    T=team.rename(columns=dict(team_score='pts',team_id='tid',team_display_name='name',three_point_field_goals_made='tpm',three_point_field_goals_attempted='tpa')).copy()
    for c in ('game_id','tid','pts','tpm','tpa'): T[c]=num(T[c])
    k=['game_id','tid','name','pts','tpm','tpa']; h=T[T.team_home_away=='home'].drop_duplicates('game_id'); a=T[T.team_home_away=='away'].drop_duplicates('game_id'); m=h[k+['game_date']].merge(a[k],on='game_id',suffixes=('_h','_a')); S=sched.drop_duplicates('game_id').copy(); S['game_id']=num(S.game_id); m=m.merge(S[['game_id','neutral_site','status_period']],on='game_id',how='left'); m['neutral']=m.neutral_site.astype(str).str.lower().isin(['true','1']).astype(int); m['per']=num(m.status_period); m['day']=pd.to_datetime(m.game_date); m['src']='files'
    if len(extra):
        x=pd.DataFrame(extra); x=x[~x.game_id.isin(set(m.game_id))]; x['day']=pd.to_datetime(x.day); m=pd.concat([m,x],ignore_index=True)
    m=m.dropna(subset=['pts_h','pts_a','tid_h','tid_a']); m=m[(m.pts_h>0)&(m.pts_a>0)&(m.pts_h!=m.pts_a)].copy(); m[['tid_h','tid_a']]=m[['tid_h','tid_a']].astype(int); m['m']=m.pts_h-m.pts_a; m['t']=m.pts_h+m.pts_a; return m.sort_values(['day','game_id']).reset_index(drop=True)
def topup(g,a,b):
    """finished games from ESPN's scoreboard for days a..b, for days the season files don't have yet"""
    o=[]; d=a
    while d<=b:
        for e in js(f"{E}/{g}-college-basketball/scoreboard?dates={d:%Y%m%d}&groups=50&limit=500").get('events',[]):
            c=(e.get('competitions') or [None])[0]
            if not c or not c['status']['type'].get('completed') or c['status']['type'].get('name')!='STATUS_FINAL': continue
            t={x['homeAway']:x for x in c['competitors']}; st=lambda x,k:next((float(s['displayValue']) for s in x.get('statistics',[]) if s['name']==k),np.nan); h,w=t['home'],t['away']
            o.append(dict(game_id=int(e['id']),tid_h=int(h['team']['id']),tid_a=int(w['team']['id']),name_h=h['team'].get('displayName'),name_a=w['team'].get('displayName'),pts_h=float(h['score']),pts_a=float(w['score']),tpm_h=st(h,'threePointFieldGoalsMade'),tpa_h=st(h,'threePointFieldGoalsAttempted'),tpm_a=st(w,'threePointFieldGoalsMade'),tpa_a=st(w,'threePointFieldGoalsAttempted'),neutral=int(bool(c.get('neutralSite'))),per=c['status'].get('period'),day=f'{d:%Y-%m-%d}',src='scoreboard'))
        d+=dt.timedelta(1)
    return o
def players(box,s):
    d=box[['game_id','game_date','athlete_id','athlete_display_name','team_id','minutes','points','field_goals_made','field_goals_attempted','three_point_field_goals_made','free_throws_made','free_throws_attempted','offensive_rebounds','defensive_rebounds','assists','steals','blocks','turnovers','fouls','rebounds']].copy(); d.columns=['game_id','day','pid','name','tid','min','pts','fgm','fga','tpm','ftm','fta','orb','drb','ast','stl','blk','to','pf','reb']
    for c in d.columns:
        if c not in('day','name'): d[c]=num(d[c])
    d=d.dropna(subset=['pid','game_id','tid']); d['min']=d['min'].fillna(0.); d=d.drop_duplicates(['game_id','pid','tid']); d['season']=s; d['day']=pd.to_datetime(d.day); d['mfg']=d.fga-d.fgm; d['mft']=d.fta-d.ftm; d[['pid','tid','game_id']]=d[['pid','tid','game_id']].astype('int64'); return d
def season_stats(d,K=150.):
    """each player's season, per 40 minutes against the average, pulled toward average when minutes are few"""
    d=d[d['min']>0]; a=d.groupby('pid')[['min']+STAT].sum(); a['gp']=d.groupby('pid').size(); a['tid']=d.groupby(['pid','tid'])['min'].sum().reset_index().sort_values('min',kind='stable').drop_duplicates('pid',keep='last').set_index('pid').tid; L=a[STAT].sum()/a['min'].sum()*40; sh=a['min']/(a['min']+K); z=(a[STAT].div(a['min'],axis=0)*40-L).mul(sh,axis=0); z['mpg']=(a['min']/a.gp-20)*a.gp/(a.gp+4); z['tid']=a.tid; raw=a[['min','gp']+STAT].copy(); return z,raw,L
class Start:
    """each team's starting value for the season: last season's results plus what this season's players did last season"""
    def __init__(o,st,P):
        s=st['season']; d=P[P['min']>0].sort_values('day',kind='stable'); k=d[['pid','tid']].drop_duplicates(); key=pd.MultiIndex.from_frame(k); o.row=key.get_indexer(pd.MultiIndex.from_frame(d[['pid','tid']])); o.day=d.day.values; o.mn=d['min'].values.astype(float); x=k.join(st['info'][FE+['tid']].rename(columns={'tid':'ptid'}),on='pid'); has=x.mpg.notna().values; fin=st['fin']; o.R1=fin.get(s-1,{}); o.R2=fin.get(s-2,{}); Z=np.zeros((len(k),len(FE)+4)); Z[:,:len(FE)]=x[FE].fillna(0.).values; Z[:,-4]=has; Z[:,-3]=(x.ptid==x.tid).values; Z[:,-2]=[o.R1.get(t,-10.) if h else 0. for t,h in zip(x.ptid,has)]; Z[:,-1]=np.minimum(3,s-x.pid.map(st['first']).fillna(s)).values
        al={t for q in range(s-4,s) if q in fin for t in fin[q]}; o.R4={t:np.mean([fin[q][t] for q in range(s-4,s) if q in fin and t in fin[q]]) for t in al}; o.Z=Z; o.tid=k.tid.values; o.c=np.zeros(len(k)); o.i=0; o.B=st['B']; o.D1=st['D1']; o.tix=None
    def __call__(o,d,T,r0):
        j=np.searchsorted(o.day,d,'left')
        if j>o.i: np.add.at(o.c,o.row[o.i:j],o.mn[o.i:j]); o.i=j
        if o.tix is None: ix={t:i for i,t in enumerate(T)}; o.tix=np.array([ix.get(t,-1) for t in o.tid])
        ti=o.tix; ok=ti>=0; n=len(T); tot=np.bincount(ti[ok],o.c[ok],n); F=np.zeros((n,o.Z.shape[1]))
        for k in range(F.shape[1]): F[:,k]=np.bincount(ti[ok],(o.c*o.Z[:,k])[ok],n)
        g1=tot>=190; F[g1]/=tot[g1][:,None]; nf=len(FE); f=dict(zip(FE,F[:,:nf].T)); old,ret,Rp,ex=F[:,-4],F[:,-3],F[:,-2],F[:,-1]; r1=np.array([o.R1.get(t,-10.) for t in T]); r2=np.array([o.R2.get(t,-10.) if o.R2 else 0. for t in T]); r4=np.array([o.R4.get(t,-10.) for t in T]); f.update(R1=r1,R2=r2,R4=r4,ret=ret,old=old,exp=ex,newR4=(1-old)*r4,newR1=(1-old)*r1,Rp=Rp)
        mu,sd,b,yb=o.B; q=((np.column_stack([f[c] for c in COL])-mu)/sd)@b+yb; u=g1&np.array([t in o.D1 and t in o.R1 for t in T]); out=r0.copy(); out[u]=q[u]; return out
def rate(G,st,P,cfg,today):
    """walk the season day by day. returns pregame margins for every game, today's ratings, and the season's final rating"""
    s=st['season']; y=(G.m-cfg['luck']*3*(G.tpm_h.fillna(0)-G.tpm_a.fillna(0)-.34*(G.tpa_h.fillna(0)-G.tpa_a.fillna(0)))).values.astype(float); T=np.unique(np.r_[G.tid_h.values,G.tid_a.values]).astype(int); ix={t:i for i,t in enumerate(T)}; n=len(T); h=G.tid_h.map(ix).values.astype(int); a=G.tid_a.map(ix).values.astype(int); loc=(1-G.neutral.values).astype(float); L1,L2=st['fin'].get(s-1),st['fin'].get(s-2); r0=np.array([(.75*L1[t]+(.1*L2[t] if (L2 is not None and t in L2) else 0.)) if t in L1 else -22. for t in T],float); Hp=st['H']; conf=st['conf']; lam=cfg['lam']
    cl=sorted({conf[t] for t in T if t in conf}); ci={c:n+1+k for k,c in enumerate(cl)}; N=n+1+len(cl); cx=np.array([ci.get(conf.get(t),-1) for t in T]); Lp=np.zeros((N,N)); Lp[np.arange(n),np.arange(n)]=lam; Lp[n,n]=3000.
    for i in range(n):
        if cx[i]>=0: Lp[i,cx[i]]-=lam; Lp[cx[i],i]-=lam; Lp[cx[i],cx[i]]+=lam
    for k in ci.values(): Lp[k,k]+=cfg['lamc']
    A=np.zeros((N,N)); b=np.zeros(N); days=G.day.values; last=None; pr=np.empty(len(G)); R=Start(st,P)
    def solve(r):
        u=np.zeros(N); u[:n]=lam*r; u[n]=3000.*Hp
        for i in range(n):
            if cx[i]>=0: u[cx[i]]-=lam*r[i]
        return sl.solve(A+Lp,b+u,assume_a='pos',check_finite=False)
    for d in np.unique(days):
        if last is not None: k=.5**((d-last)/day1/60.); A*=k; b*=k
        last=d; x=solve(R(d,T,r0)); q=np.where(days==d)[0]; p=x[h[q]]-x[a[q]]+x[n]*loc[q]; pr[q]=p; u=p+np.clip(y[q]-p,-25.,25.)
        for hh,aa,l,v in zip(h[q],a[q],loc[q],u):
            A[hh,hh]+=1; A[aa,aa]+=1; A[hh,aa]-=1; A[aa,hh]-=1; A[n,n]+=l*l; A[hh,n]+=l; A[n,hh]+=l; A[aa,n]-=l; A[n,aa]-=l; b[hh]+=v; b[aa]-=v; b[n]+=l*v
    now=np.datetime64(today); k=.5**(max(0.,(now-last)/day1)/60.); A*=k; b*=k; r=R(now,T,r0); x=solve(r); rating={int(t):float(v) for t,v in zip(T,x[:n])}; start={int(t):float(v) for t,v in zip(T,r)}
    X=np.zeros((n,n)); v=np.zeros(n); np.add.at(X,(h,h),1.); np.add.at(X,(a,a),1.); np.add.at(X,(h,a),-1.); np.add.at(X,(a,h),-1.); z=y-Hp*loc; np.add.at(v,h,z); np.add.at(v,a,-z); X[np.diag_indices(n)]+=1.5; f=sl.solve(X,v+1.5*r0,assume_a='pos'); D1=st['D1']; f=f-f[np.array([t in D1 for t in T])].mean(); dn=(days-days.min())/day1; k=(loc>0)&(dn>45)&np.array([p in D1 and q in D1 for p,q in zip(G.tid_h.values,G.tid_a.values)]); e=float((y[k]-pr[k]).mean()) if k.sum()>200 else 0.
    return pr,dict(rating=rating,start=start,H=float(x[n])),({int(t):float(v) for t,v in zip(T,f)},Hp+.6*e)
def totals(G,st,cfg,today):
    """expected points in each game: a team habit for each side plus the league's level"""
    s=st['season']; y=(G.t*40/(40+5*G.ot)-cfg['tluck']*3*(G.tpm_h.fillna(0)+G.tpm_a.fillna(0)-.34*(G.tpa_h.fillna(0)+G.tpa_a.fillna(0)))).values.astype(float); T=np.unique(np.r_[G.tid_h.values,G.tid_a.values]).astype(int); ix={t:i for i,t in enumerate(T)}; n=len(T); h=G.tid_h.map(ix).values.astype(int); a=G.tid_a.map(ix).values.astype(int); L1,L2=st['tf'].get(s-1),st['tf'].get(s-2); r0=np.array([(.6*L1[t]+(.1*L2[t] if (L2 is not None and t in L2) else 0.)) if t in L1 else 0. for t in T],float); lv=np.r_[np.full(n,4.),40.]; A=np.zeros((n+1,n+1)); b=np.zeros(n+1); days=G.day.values; last=None; pr=np.empty(len(G)); rr=np.r_[r0,st['T']]
    def solve(): M=A.copy(); M[np.diag_indices(n+1)]+=lv; return sl.solve(M,b+lv*rr,assume_a='pos',check_finite=False)
    for d in np.unique(days):
        if last is not None: k=.5**((d-last)/day1/60.); A*=k; b*=k
        last=d; x=solve(); q=np.where(days==d)[0]; pr[q]=x[h[q]]+x[a[q]]+x[n]
        for hh,aa,v in zip(h[q],a[q],y[q]):
            for i in (hh,aa,n):
                b[i]+=v
                for j in (hh,aa,n): A[i,j]+=1
    k=.5**(max(0.,(np.datetime64(today)-last)/day1)/60.); A*=k; b*=k; x=solve(); X=np.zeros((n+1,n+1)); v=np.zeros(n+1)
    for hh,aa,w in zip(h,a,y):
        for i in (hh,aa,n):
            v[i]+=w
            for j in (hh,aa,n): X[i,j]+=1
    l2=np.r_[np.full(n,1.5),40.]; X[np.diag_indices(n+1)]+=l2; f=sl.solve(X,v+l2*rr,assume_a='pos'); return pr,dict(rating={int(t):float(z) for t,z in zip(T,x[:n])},base=float(x[n])),({int(t):float(z) for t,z in zip(T,f[:n])},float(f[n]))
def floor(st,P,teams,today,K=150.):
    """each player's worth and share of minutes going into today, for the teams asked"""
    B_=st['B']; bs=(B_[2]/B_[1])[[COL.index(k) for k in FE]]; raw,L=st['raw'],st['L'].values; now=np.datetime64(today); out={}
    for t in teams:
        d=P[(P.tid==t)&(P.day.values<now)]; ids=P[(P.tid==t)].pid.unique(); a=P[P.pid.isin(ids)&(P.day.values<now)&(P['min']>0)]; age=((now-d.day.values)/day1); d=d.assign(w60=d['min'].values*.5**(age/60.),w10=d['min'].values*.5**(age/10.)); k=pd.DataFrame(index=pd.Index(ids,name='pid')); k[['w60','w10']]=d.groupby('pid')[['w60','w10']].sum(); q=a[a.tid==t].groupby('pid'); cS=q[STAT].sum().reindex(ids).fillna(0.); cm=q['min'].sum().reindex(ids).fillna(0.); cg=q.size().reindex(ids).fillna(0.); pm=raw['min'].reindex(ids).fillna(0.)*.5; pS=raw[STAT].reindex(ids).fillna(0.)*.5; pg=raw.gp.reindex(ids).fillna(0.)*.5
        M=(cm+pm).values; z=((cS.values+pS.values)/np.maximum(M,1)[:,None]*40-L)*(M/(M+K))[:,None]; gp=(cg+pg).values; mpg=(M/np.maximum(gp,.5)-20)*gp/(gp+4); mpg[M==0]=-12.; z[M==0]=0.; k['V']=z@bs[:-1]+mpg*bs[-1]; k['name']=d.drop_duplicates('pid',keep='last').set_index('pid').name.reindex(ids); lg=d[d['min']>0].groupby('game_id').day.max(); k['missed']=True
        if len(lg): lastg=lg.index[np.argmax(lg.values)]; k['missed']=~k.index.isin(d[(d.game_id==lastg)&(d['min']>0)].pid); k['last']=str(lg.max())[:10]
        k['gp']=cg.values; k['mpg']=np.where(cg>0,cm.values/np.maximum(cg.values,1),0.); k['ppg']=np.where(cg>0,cS.pts.values/np.maximum(cg.values,1),0.); out[t]=k.fillna({'w60':0.,'w10':0.})
    return out
def key(n): 
    import re,unicodedata; n=unicodedata.normalize('NFKD',n or '').encode('ascii','ignore').decode().lower(); return re.sub(r'\b(jr|sr|ii|iii|iv)\b|[^a-z]','',n)
def lineup(k,report):
    """share of the team's rated strength gained or lost by who can play. report: {name:(status,chance)} or None when there is no official report"""
    wa=k.w60/k.w60.sum(); who=[]
    if report is None: p=np.where(k.missed,0.,1.); why='last game'
    else:
        R={key(n):v for n,v in report.items()}; miss=0. if len(R)>=8 else 1.; p=np.array([R[key(n)][1] if key(n) in R else miss for n in k.name]); why='official report'   # a full list names everyone still on the team
    e=k.w10*p
    if e.sum()<=0: return 0.,[]
    e=e/e.sum(); sh=(e-wa)*k.V; tot=k.w10.sum()
    for (i,r),q in zip(k.iterrows(),p):
        if q<1 and r.w60/k.w60.sum()>=.04: who.append(dict(name=r['name'],chance=float(q),mpg=round(float(r.mpg),1),ppg=round(float(r.ppg),1)))
    return float(sh.sum()),sorted(who,key=lambda w:-w['ppg'])
def save_state(st,p):
    """the season's starting point as plain numbers, so any version of Python can read it"""
    k=lambda d:{str(a):b for a,b in d.items()}; m=dict(season=st['season'],H=st['H'],T=st['T'],fin={str(q):k(v) for q,v in st['fin'].items()},tf={str(q):k(v) for q,v in st['tf'].items()},D1=sorted(int(t) for t in st['D1']),conf=k(st['conf']),edge={str(q):{str(t):list(x) for t,x in v.items()} for q,v in st['edge'].items()},yb=float(st['B'][3]),info_cols=list(st['info'].columns),raw_cols=list(st['raw'].columns),L_cols=list(st['L'].index))
    np.savez_compressed(p,meta=np.array(json.dumps(m)),info_id=st['info'].index.values.astype('int64'),info=st['info'].values.astype(float),raw_id=st['raw'].index.values.astype('int64'),raw=st['raw'].values.astype(float),L=st['L'].values.astype(float),first_id=np.array(list(st['first']),'int64'),first=np.array(list(st['first'].values()),'int64'),B0=np.asarray(st['B'][0],float),B1=np.asarray(st['B'][1],float),B2=np.asarray(st['B'][2],float))
def load_state(p):
    z=np.load(p,allow_pickle=False); m=json.loads(str(z['meta'])); i=lambda d:{int(a):b for a,b in d.items()}; info=pd.DataFrame(z['info'],index=pd.Index(z['info_id'],name='pid'),columns=m['info_cols']); raw=pd.DataFrame(z['raw'],index=pd.Index(z['raw_id'],name='pid'),columns=m['raw_cols'])
    return dict(season=m['season'],H=m['H'],T=m['T'],fin={int(q):i(v) for q,v in m['fin'].items()},tf={int(q):i(v) for q,v in m['tf'].items()},D1=set(m['D1']),conf=i(m['conf']),edge={int(q):{int(t):tuple(x) for t,x in v.items()} for q,v in m['edge'].items()},B=(z['B0'],z['B1'],z['B2'],m['yb']),info=info,raw=raw,L=pd.Series(z['L'],index=m['L_cols']),first=dict(zip(z['first_id'].tolist(),z['first'].tolist())))
def advance(st,g,dl):
    """after a season is over, make the starting point for the next one"""
    cfg=SET[g]; s=st['season']; f=fetch(g,s,dl,True); st=dict(st); st['conf']=confs(f['sched']); G=games(f['team'],f['sched']); G['ot']=(num(G.per)-(2 if g=='mens' else 4)).clip(lower=0).fillna(0); n=pd.concat([G.tid_h,G.tid_a]).value_counts(); st['D1']={int(t) for t,k in n.items() if k>=15}; P=players(f['player'],s); pr,_,(fin,H)=rate(G,st,P,cfg,str(G.day.max())[:10]); _,_,(tf,Tb)=totals(G,st,cfg,str(G.day.max())[:10]); z,raw,L=season_stats(P); new=dict(st,season=s+1,H=H,T=Tb,info=z,raw=raw,L=L); new['fin']={**{k:v for k,v in st['fin'].items() if k>=s-3},s:fin}; new['tf']={**{k:v for k,v in st['tf'].items() if k>=s-1},s:tf}; F=dict(st['first'])
    for p in P[P['min']>0].pid.unique(): F.setdefault(int(p),s)
    new['first']=F; r=pd.Series(G.m.values-pr); k=(G.neutral==0)&G.tid_h.isin(st['D1'])&G.tid_a.isin(st['D1']); r=r-r[k].mean(); ed=dict(st['edge']); ed[s]={int(t):(float(a),int(b),float(c),int(e)) for t,a,b,c,e in [(t,r[k&(G.tid_h==t)].sum(),(k&(G.tid_h==t)).sum(),r[k&(G.tid_a==t)].sum(),(k&(G.tid_a==t)).sum()) for t in st['D1']]}; new['edge']={q:v for q,v in ed.items() if q>=s-4}; return new
def confs(sched):
    c={}
    for t,k in zip(np.r_[num(sched.home_id),num(sched.away_id)],np.r_[num(sched.home_conference_id),num(sched.away_conference_id)]):
        if t==t and k==k: c[int(t)]=int(k)
    return c
def home_edge(st,t):
    a=[st['edge'][q][t] for q in st['edge'] if t in st['edge'][q]]; n=sum(x[1] for x in a); n2=sum(x[3] for x in a)
    return 0. if n<20 or n2<20 else (sum(x[0] for x in a)/n+sum(x[2] for x in a)/n2)/2*n/(n+60)
