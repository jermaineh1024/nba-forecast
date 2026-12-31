"""The live test of the sheet's price calculator, and the full paper trail. From Dec 31, 2026.

Every run of the sheet leaves one document that is written once and never changed: each page that was read, when it was posted and when it was read; what the engine
and the trial said about every player and game; and DraftKings' points line for each player at that moment. The next morning the lines are scored.

python3 live.py log ENGINE WORK SHEET.json TRIAL.json OUT        run right after sheet.py and trial.py
python3 live.py score ENGINE WORK OUTDIR FILE [FILE]              FILE: what db_query or db_list saved for the collections "log" and "live_results"

The question was fixed before the first night: is the sheet's realistic chance (the price with its cut taken out, plus 15% of the gap to my number) closer to what
happens than the price alone, on the last line saved before each tip? One answer, when the regular season ends. Pretend money only. Changes no forecast."""
import sys, os, json, math, glob, hashlib, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import datetime as dt
import numpy as np, pandas as pd
import league
SAY, END = .15, '2027-04-11'
PROPS = 'https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{0}/competitions/{0}/odds/100/propBets?limit=1000&page={1}'
ODDS = json.load(open(os.path.join(HERE, 'odds.json'))); need = lambda o: -o/(100-o) if o < 0 else 100/(100+o); logit = lambda p: math.log(p/(1-p))


def over(mu, line):
    """Chance of more than `line` points for a player projected at mu: the same table the sheet uses (sheet.chances), not rounded."""
    mu = max(float(mu), .5); v = ODDS['var']; sd = max(v[0]+v[1]*mu+v[2]*mu*mu, 4)**.5; s = next(ODDS['shape'][i] for i, (lo, hi) in enumerate(ODDS['buckets']) if lo <= mu < hi)
    return min(max(1-float(np.interp((math.floor(line)+.5-mu)/sd, s, np.linspace(0, 1, len(s)))), .01), .99)


def mix(mine, price, say=SAY): f = logit(price); return 1/(1+math.exp(-f-say*(logit(mine)-f)))


def num(s):
    try: return float(str(s).replace('+', '').replace('EVEN', '100'))
    except ValueError: return None


def clock(s):
    """When a player price last changed. ESPN's clock on these runs exactly 3 hours ahead of UTC (found Dec 30, 2026: a price stamped 04:49 was read at 01:57), so 3 hours come off."""
    try: return (dt.datetime.fromisoformat(s.replace('Z', '+00:00'))-dt.timedelta(hours=3)).astimezone(dt.timezone.utc)
    except ValueError: return None


def props(gid, R):
    """DraftKings' points lines for one game -> {player id: (line, over price, under price, ESPN's own stamp)}, and the reads."""
    items, reads, page, pages = [], [], 1, 1
    while page <= min(pages, 6):
        url = PROPS.format(gid, page); raw = league.fetch(url); at = R.now()
        try: d = json.loads(raw or b'')
        except ValueError: break
        items += d.get('items', []); pages = int(d.get('pageCount') or 1); reads.append(dict(what='DraftKings player prices, as ESPN keeps them', url=url, read_utc=R.utc(at), sha256=hashlib.sha256(raw).hexdigest())); page += 1
    by, out = {}, {}
    for i in items:
        if (i.get('type') or {}).get('name') != 'Total Points': continue
        a = str((i.get('athlete') or {}).get('$ref', '')).split('/athletes/')[-1].split('?')[0]; o = i.get('odds') or {}
        if a.isdigit(): by.setdefault(int(a), []).append((num((o.get('total') or {}).get('value')), num((o.get('american') or {}).get('value')), i.get('lastUpdated') or ''))
    for a, z in by.items():                                    # listed in pairs, over first
        c = [(x[0], x[1], y[1], max(x[2], y[2])) for x, y in zip(z[0::2], z[1::2]) if x[0] is not None and x[0] == y[0] and x[1] and y[1] and abs(x[1]) >= 100 and abs(y[1]) >= 100]; c = [q for q in c if 1 < need(q[1])+need(q[2]) < 1.2]
        if c: out[a] = min(c, key=lambda q: abs(need(q[1])-need(q[2])))
    return out, reads


def prints(folder):
    h = hashlib.sha256(); [h.update(open(p, 'rb').read()) for p in sorted(glob.glob(os.path.join(folder, '*'))) if os.path.isfile(p)]; return h.hexdigest()


def log(a, R):
    B = R.load(a.work); now = R.now(); day = B['day']; sheet, trial = (json.load(open(p, encoding='utf-8')) for p in (a.sheet, a.trial)); p = os.path.join(a.work, 'reads.json'); reads = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else []; step = now.astimezone(R.ET).strftime('%H%M'); G, P, L, none, odd = [], [], [], 0, 0
    if B['games'] is None: print('no games today, nothing to log'); return
    gid = {f'{R.AB[r.away]}-{R.AB[r.home]}': (int(r.game_id), R.tip_of(r)) for r in B['games'].itertuples()}; ok = {g['id'] for g in sheet['games'] if not g.get('started') and gid[g['id']][1] > now}
    for g in sheet['games']:
        if g['id'] in ok: s = 1 if g['pick'] == g['home'] else -1; G.append(dict(id=g['id'], gid=gid[g['id']][0], tip=g['tip'], home_by=round(s*g['by'], 1), home_chance=round(g['chance'] if s > 0 else 100-g['chance'], 1), late=g.get('late'), not_filed=g.get('not_reported', []), waiting_on=[w['name'] for w in g.get('wait', [])], may_sit=g.get('may_sit', []), dk=g.get('dk')))
    for q in trial['players']:
        if q['game'] in ok: P.append({k: q[k] for k in ('gid', 'a', 'team', 'name', 'min', 'pts', 'reb', 'ast', 't_pts', 't_reb', 't_ast')})
    mine = {(q['gid'], q['a']): q for q in P}
    for t in sorted(ok):
        lines, r = props(gid[t][0], R); reads += r
        for who, (line, po, pu, when) in lines.items():
            q = mine.get((gid[t][0], who))
            if q is None: none += 1; continue
            f = need(po)/(need(po)+need(pu)); e, w = over(q['pts'], line), over(q['t_pts'], line); t_ = clock(when); odd += t_ is not None and t_ > R.now()+dt.timedelta(minutes=2); L.append(dict(gid=q['gid'], a=who, name=q['name'], line=line, over=int(po), under=int(pu), price_changed_utc=R.utc(t_) if t_ else None, price=round(f, 4), engine=round(e, 4), trial=round(w, 4), mix=round(mix(e, f), 4), mix_trial=round(mix(w, f), 4)))
    doc = dict(date=day, step=step, made_utc=R.utc(now), numbers_utc=dict(sheet=sheet['made_at'], trial=trial['made_at']), data_through=B['through'], programs=dict(engine=prints(a.engine), sheet=prints(HERE)), say=SAY, price_clock='price_changed_utc is ESPN\'s own stamp less 3 hours, because its clock on player prices runs 3 hours ahead', reads=reads, games=G, players=P, lines=L); s = json.dumps(doc, ensure_ascii=False, separators=(',', ':'), allow_nan=False); open(a.out, 'w', encoding='utf-8').write(s)
    print(f"LOG {day} {step}: {len(G)} games, {len(P)} players, {len(L)} DraftKings points lines ({none} more for players without a number here), {len(reads)} reads, {len(s)//1024} KB -> {os.path.abspath(a.out)}"+(f' | NOTE: {odd} price times are still in the future, so ESPN changed its clock' if odd else '')+f"\nSAVE ONCE log/{day}-{step}")


def saved(path):
    out = {}
    for q in (open(path, encoding='utf-8') if path and os.path.exists(path) else []):
        try: d = json.loads(q)
        except ValueError: continue
        if isinstance(d, dict) and 'id' in d and isinstance(d.get('data'), dict): out[d['id'].split('/')[-1]] = d['data']
    return out


def tally(rows, pts):
    """Sums for one set of lines, one line a player: how far each chance was from what happened, and the pretend bets the calculator would have liked."""
    o = dict(n=0, price=0., mix=0., mix_trial=0., engine=0., trial=0., bets=0, won=0, profit=0.)
    for q in rows:
        s = pts.get((q['gid'], q['a']))
        if s is None or s == q['line']: continue
        y = float(s > q['line']); o['n'] += 1
        for k in ('price', 'mix', 'mix_trial', 'engine', 'trial'): o[k] += (q[k]-y)**2
        for p, odds, hit in ((q['mix'], q['over'], y == 1), (1-q['mix'], q['under'], y == 0)):
            if p > need(odds): o['bets'] += 1; o['won'] += hit; o['profit'] += (100*(1/need(odds)-1) if hit else -100)
    return {k: (int(v) if k in ('n', 'bets', 'won') else round(float(v), 4)) for k, v in o.items()}


def score(a, R):
    B = R.load(a.work); S = B['S']; b = S.box[S.box.mins > 0]; pts = {(int(g), int(p)): float(v) for g, p, v in zip(b.game_id, b.a, b.points)}; final = {int(v) for v in S.past.game_id}; logs, res = {}, {}
    for f in a.files:
        for k, d in saved(f).items(): (logs if 'lines' in d else res)[k] = d
    os.makedirs(a.out, exist_ok=True); calls = []
    for day in sorted({d['date'] for d in logs.values()}):
        D = sorted((d for d in logs.values() if d['date'] == day), key=lambda d: d['made_utc'])
        if day in res or day >= B['day']: continue
        if any(g['gid'] not in final for d in D for g in d['games']) and (pd.Timestamp(B['day'])-pd.Timestamp(day)).days < 3: print(f'{day}: waiting, not every game is in the data yet'); continue
        first, last = {}, {}
        for d in D:
            for q in d['lines']: first.setdefault((q['gid'], q['a']), q); last[q['gid'], q['a']] = q
        r = dict(date=day, last=tally(last.values(), pts), first=tally(first.values(), pts)); res[day] = r; fn = os.path.abspath(os.path.join(a.out, f'live_{day}.json')); json.dump(r, open(fn, 'w'), separators=(',', ':')); calls.append(dict(op='set', path=f'live_results/{day}', file_path=fn)); print(f"{day}: {r['last']['n']} lines scored")
    print('SAVE THESE\n'+json.dumps(calls) if calls else 'NOTHING TO SCORE'); T = [d['last'] for k, d in sorted(res.items()) if d['last']['n']]; n = sum(d['n'] for d in T)
    if not n: return
    k = lambda c: sum(d[c] for d in T); x = np.array([d['price']-d['mix'] for d in T]); w = np.array([d['n'] for d in T], float); m = x.sum()/n; N = len(T); se = (((x-m*w)**2).sum()*N/(N-1))**.5/n if N > 9 else None; over_ = max(res) >= END
    print(f"PRICE TEST SO FAR: {n} player lines, {N} nights | miss (lower is better): price alone {k('price')/n:.4f}, realistic chance {k('mix')/n:.4f}, my number alone {k('engine')/n:.4f}"+(f' | realistic chance closer by {m*1e4:+.1f} per 10,000, 95% range {(m-1.96*se)*1e4:+.1f} to {(m+1.96*se)*1e4:+.1f}' if se else '')+f" | pretend bets it liked: {k('bets')}, won {k('won')}, {k('profit'):+.0f} dollars"+(' | THE ANSWER: '+('the realistic chance is better than the price alone' if se and m-1.96*se > 0 else 'worse than the price alone' if se and m+1.96*se < 0 else 'no difference shown') if over_ else ' | no verdict before the regular season ends April 11'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); s = ap.add_subparsers(dest='cmd', required=True); r = s.add_parser('log'); [r.add_argument(k) for k in ('engine', 'work', 'sheet', 'trial', 'out')]; c = s.add_parser('score'); [c.add_argument(k) for k in ('engine', 'work', 'out')]; c.add_argument('files', nargs='+'); a = ap.parse_args(); sys.path.insert(0, a.engine); import record as R
    (log if a.cmd == 'log' else score)(a, R)
