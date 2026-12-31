#!/usr/bin/env python3
"""python3 uk_daily.py WORKDIR [--said SAVED_FILE] [--day YYYY-MM-DD]
Every Kentucky team: next event, last result, and a tested prediction where one is possible. Writes uk.json and uk_said.json and prints what to save."""
import sys,os,json,datetime as dt,traceback,re
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import numpy as np
import hoops as hp,uk_hoops as uh,uk_other as uo
from zoneinfo import ZoneInfo
ET=ZoneInfo('America/New_York')
def pct(x): return f'{round(100*x)}%'
def fmt(d): d=dt.date.fromisoformat(d); return f'{d:%a %b} {d.day}'
def load_docs(f):
    """the documents in a file the database tool saved: one JSON object per line, with or without a wrapper around each"""
    if not f or not os.path.exists(f): return []
    raw=open(f,encoding='utf-8').read(); o=[]
    def take(x):
        if isinstance(x,list): [take(y) for y in x]
        elif isinstance(x,dict):
            if isinstance(x.get('games'),list) and x.get('made'): o.append(x)
            else: [take(x[k]) for k in ('data','docs','documents','items','value','content') if isinstance(x.get(k),(dict,list))]
    try: take(json.loads(raw))
    except Exception:
        for q in raw.splitlines():
            q=q.strip()
            if q.startswith('{'):
                try: take(json.loads(q))
                except Exception: pass
    return o
def results(calls):
    """final scores for games I made a call on. calls: {(sport,id): day}. looks in the season each call belongs to"""
    P={'mens':'basketball/mens-college-basketball','womens':'basketball/womens-college-basketball',**{k:v['path'] for k,v in uo.SP.items()}}; U={'mens':'96','womens':'96',**{k:v['uk'] for k,v in uo.SP.items()}}; o={}
    def season(sp,d): d=dt.date.fromisoformat(d); return uo.yr(sp,d) if sp in uo.SP else d.year+(d.month>=9)
    for sp,y in sorted({(sp,season(sp,d)) for (sp,_),d in calls.items() if sp in P}):
        for ty in ('','&seasontype=2') if sp=='football' else ('',):   # football's bowl and regular season come in two lists
            for e in hp.js(f'{uo.S}{P[sp]}/teams/{U[sp]}/schedule?season={y}{ty}').get('events',[]):
                c=e['competitions'][0]
                if not c['status']['type'].get('completed') or c['status']['type'].get('name') in('STATUS_POSTPONED','STATUS_CANCELED') or (sp,int(e['id'])) not in calls: continue
                t={str(x['team']['id']):x for x in c['competitors']}; g=lambda x:float((x.get('score') or {}).get('value') if isinstance(x.get('score'),dict) else x.get('score')); me=t.pop(U[sp]); op=list(t.values())[0]
                try: o[(sp,int(e['id']))]=(g(me),g(op))
                except Exception: pass
    return o
def record(docs):
    """score every call that was saved before its game started, using the last one saved"""
    last={}
    for d in sorted(docs,key=lambda d:d.get('made','')):
        for g in d.get('games',[]):
            st=g.get('start')
            if st and d.get('made','')<st: last[(g['sport'],int(g['id']))]=dict(g,made=d['made'])
    if not last: return dict(n=0,games=[])
    R=results({k:g['day'] for k,g in last.items()}); o=[]
    for k,g in last.items():
        if k in R:
            a,b=R[k]; w=1. if a>b else 0. if a<b else .5; fav=max(('win',g['win']),('tie',g.get('tie') or 0.),('loss',1-g['win']-(g.get('tie') or 0.)),key=lambda x:x[1])[0]; got='win' if w==1 else 'loss' if w==0 else 'tie'; o.append(dict(sport=g['sport'],day=g['day'],opp=g['opp'],home=g['home'],win=g['win'],us=int(a),them=int(b),said_us=g.get('us'),said_them=g.get('them'),right=fav==got,line=g.get('line'),off=None if g.get('margin') is None else round(abs((a-b)-g['margin']),1),brier=(g['win']-w)**2))
    o.sort(key=lambda g:g['day'],reverse=True); n=len(o); m=[g['off'] for g in o if g['off'] is not None]
    return dict(n=n,right=sum(g['right'] for g in o),avg_off=round(float(np.mean(m)),1) if m else None,expect=round(sum(max(g['win'],1-g['win']) for g in o),1),brier=round(float(np.mean([g['brier'] for g in o])),4) if n else None,games=[{k:v for k,v in g.items() if k!='brier'} for g in o[:20]])
def main():
    a=sys.argv[1:]; work=a[0]; os.makedirs(work,exist_ok=True); op=lambda k:a[a.index(k)+1] if k in a else None; now=dt.datetime.now(ET); today=dt.date.fromisoformat(op('--day')) if op('--day') else now.date(); st=H+'/state'; prob=[]; out=dict(date=f'{today}',made=now.isoformat(timespec='seconds'),made_text=now.strftime('%-I:%M %p ET')); said=[]
    def safe(nm,f):
        try: return f()
        except (Exception,SystemExit) as e: prob.append(nm); print('note:',nm,'could not be read today:',str(e)[:160]); os.environ.get('UK_DEBUG') and traceback.print_exc(); return None
    out['hoops']={}
    for g in ('womens','mens'):
        try: r=uh.run(g,today,st,work+'/dl')
        except SystemExit as e:   # before a season's first games there is no file yet: that's normal in the fall
            r=None
            if today.month not in(9,10,11): prob.append(hp.SET[g]['name']); print('note:',e)
        except Exception as e:
            r=None; prob.append(hp.SET[g]['name']); print('note:',hp.SET[g]['name'],'could not be worked out:',str(e)[:160]); os.environ.get('UK_DEBUG') and traceback.print_exc()

        if r is None:   # schedule only
            def bare():
                y=today.year+1 if today.month>=9 else today.year; S,rec,_=uh.schedule(g,y); up=[e for e in S if e['state']=='pre']; return dict(team=hp.SET[g]['name'],season=y,bare=True,record=rec,games=[dict(id=e['id'],day=f"{uh.et(e['utc']).date():%Y-%m-%d}",opp=e['opp'],home=e['home'],ntl=e['ntl']) for e in up[:6]],done=[])
            r=safe(hp.SET[g]['name']+' schedule',bare)
        if r:
            for q in r['games']:
                if q.get('win') is not None and 'players' in q:
                    z=dt.datetime.strptime(f"{q['day']} {q['time']}",'%Y-%m-%d %I:%M %p').replace(tzinfo=ET) if q['time'] else None; said.append(dict(sport=g,id=q['id'],day=q['day'],start=z.isoformat(timespec='seconds') if z else None,opp=q['opp'],home=q['home'],win=q['win'],margin=q['margin'],us=q['us'],them=q['them'],own=q['own'],total=q['total'],line=q['line']['uk'] if q.get('line') else None,ou=(q.get('line') or {}).get('total')))
            out['hoops'][g]=r
    ost=json.load(open(st+'/other_state.json')); out['other']={}
    for sp in uo.SP:
        def go(sp=sp):
            y=uo.yr(sp,today); up=uo.upcoming(sp,y); f=[q for q in up if dt.date.fromisoformat(q['day'])>=today]
            if not f or (dt.date.fromisoformat(f[0]['day'])-today).days>75: return dict(sport=sp,season=y,games=[],test=ost[sp]['test'],first=f[0] if f else None)
            return uo.sport(sp,today,ost,work+'/sb')
        r=safe(sp,go)
        if r:
            out['other'][sp]=r
            for q in r['games']:
                if (dt.date.fromisoformat(q['day'])-today).days<=4 and q['time']: z=dt.datetime.strptime(f"{q['day']} {q['time']}",'%Y-%m-%d %I:%M %p').replace(tzinfo=ET); said.append(dict(sport=sp,id=q['id'],day=q['day'],start=z.isoformat(timespec='seconds'),opp=q['opp'],home=q['home'],win=q['win'],tie=q.get('tie'),margin=q.get('margin')))
    out['gym']=safe('gymnastics',lambda:uo.gym(today,json.load(open(st+'/gym_state.json'))) if today.month in(12,1,2,3,4) else dict(games=[]))
    T=[]; ESP=dict(wvball='volleyball')
    for c,n in uo.TEAMS:
        r=safe(n+' page',lambda:uo.school(c,today)); 
        if r is None: T.append(dict(code=c,name=n,miss=True)); continue
        spring=c in('baseball','softball','mten','wten'); wait=c in('baseball','softball','mten','wten','mgolf','wgolf','stunt') and today.month in(7,8,9,10,11,12,1,2); k=[x for x in r if x['res'] and not x['exh'] and not(spring and dt.date.fromisoformat(x['day']).month>=8)]; W,L_,Ti=(sum(x['res']==z for x in k) for z in 'WLT'); done=[x for x in r if x['day']<f'{today}' or x['res'] or x['score']]; done=[x for x in done if not(x['exh'] and any(not y['exh'] for y in done))]; up=[x for x in r if x['day']>=f'{today}' and not x['res'] and not x['score']]; sl=lambda x:{a:b for a,b in x.items() if b not in(None,'',False)} if x else None; T.append(dict(code=c,name=n,rec=[W,L_,Ti] if k else None,last=sl(done[-1]) if done and not(spring and dt.date.fromisoformat(done[-1]['day']).month>=8) else None,next=sl(up[0]) if up else None,then=[sl(x) for x in up[1:4]],over=bool(done) and not up and not wait,wait=bool(wait and not up),rows=len(r)))
    if sum(bool(t.get('rows')) for t in T)<5:   # the school's site changed or is down: say so instead of 'no schedule'
        prob.append('the school schedule pages'); T=[dict(code=t['code'],name=t['name'],miss=True) for t in T]
    out['teams']=T; out['tests']=json.load(open(st+'/tests.json')); out['record']=safe('my record',lambda:record(load_docs(op('--said')))) or dict(n=0,games=[]); out['problems']=prob
    f=lambda o:o.item() if hasattr(o,'item') else str(o); json.dump(out,open(work+'/uk.json','w'),default=f,separators=(',',':'),ensure_ascii=False); json.dump(dict(date=f'{today}',made=out['made'],games=said),open(work+'/uk_said.json','w'),default=f,separators=(',',':'),ensure_ascii=False)
    for g in ('womens','mens'):
        r=out['hoops'].get(g)
        if not r: continue
        for q in r['games'][:2]:
            if q.get('win') is None: continue
            print(f"{r['team']}: {fmt(q['day'])} {q['time'] or 'time not set'} {'vs' if q['home'] else 'at'} {q['opp']} | Kentucky {pct(q['win'])}, {q['us']}-{q['them']} | my own margin {q['own']:+}"+(f", DraftKings {q['line']['uk']:+} for Kentucky" if q.get('line') else ', no sportsbook line yet')+(' | SEC report posted '+dt.datetime.fromisoformat(q['report']['posted']).strftime('%a %-I:%M %p ET') if q.get('report') and q['report']['posted'] else '')+('; Kentucky missing '+', '.join(w['name']+('' if w['chance']==0 else f" ({pct(w['chance'])})") for w in q['out_uk']) if q.get('out_uk') else '')+('; '+q['opp']+' missing '+', '.join(w['name']+('' if w['chance']==0 else f" ({pct(w['chance'])})") for w in q['out_opp']) if q.get('out_opp') else ''))
        if r.get('project'): print(f"   record {r['w']}-{r['l']}, on pace for {r['project']['w']}-{r['project']['l']}, SEC {r['project']['secw']}-{r['project']['secl']}, rated {r['place']} of {r['of']}")
    for sp,r in out['other'].items():
        for q in r['games'][:1]: print(f"{sp}: {fmt(q['day'])} {'vs' if q['home'] else 'at'} {q['opp']} {pct(q['win'])}"+(f", tie {pct(q['tie'])}" if q.get('tie') else '')+(' (early number)' if q.get('early') else ''))
    for q in (out['gym'] or {}).get('games',[])[:1]: print('gymnastics:',fmt(q['day']),'vs' if q['home'] else 'at',q['opp'],pct(q['win']) if q.get('win') else 'more than two teams, no chance given')
    rc=out['record']; print('KENTUCKY RECORD:',f"{rc['right']} of {rc['n']} calls right, margins off by {rc['avg_off']} on average" if rc['n'] else 'no scored calls yet'); 
    if prob: print('COULD NOT READ:',', '.join(prob))
    if any(hp.SET[g]['name'] in prob for g in ('womens','mens')) or 'the school schedule pages' in prob: print('TRY AGAIN: a main source could not be read. Run it once more. If this line comes back, save nothing.'); sys.exit(2)
    print('SAVE UK: uk/'+f'{today}',os.path.abspath(work+'/uk.json'),os.path.getsize(work+'/uk.json'),'bytes')
    if said: print('SAVE UK ONCE: uk_said/'+f'{today}-'+now.strftime('%H%M'),os.path.abspath(work+'/uk_said.json'))
if __name__=='__main__': main()
