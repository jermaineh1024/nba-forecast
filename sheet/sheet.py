"""One day's sheet for the page "NBA daily sheet". Reads, never writes, the record.

Dec 30, 2026, third version: winning margins and player points chances are counted from past games (odds.json); each game says which unsettled
player is worth waiting for (the engine is run with him in and with him out); and each game carries the chance that late news still moves it by 4 or
more points (late.py), so a team that has not filed its injury report is no longer called settled. For such a team it names who might sit, from his own record (rest.py).

python3 sheet.py ENGINE WORK OUT [--results FILE] [--prior FILE] [--morning FILE]
  WORK/built.pkl    made by: record.py start WORK
  WORK/report.txt   injuries, in record.py's report format (needed)
  WORK/lines.txt    DraftKings, in record.py's lines format (optional)
  WORK/fanduel.txt  first line: when it was read; then: TEAM, spread, price   e.g. Toronto Raptors, -8.5, -110 (optional)
  WORK/sources.txt  one line: where the injuries came from and when (optional)
Exit 0 ok, 2 stop. All chances come from the engine; nothing here changes a forecast."""
import sys, os, json, argparse
ap = argparse.ArgumentParser(); ap.add_argument('engine'); ap.add_argument('work'); ap.add_argument('out')
for k in ('results', 'prior', 'morning'): ap.add_argument('--'+k)
a = ap.parse_args(); sys.path[:0] = [a.engine, os.path.dirname(os.path.abspath(__file__))]
import copy, numpy as np
import record as R, model, late as LATE, rest as REST
def stop(m): print('STOP:', m); sys.exit(2)
def docs(p):
    """The file db_list saved: one {id, data} a line, after an optional notice."""
    out = {}
    for q in (open(p, encoding='utf-8') if p and os.path.exists(p) else []):
        try: d = json.loads(q)
        except ValueError: continue
        if isinstance(d, dict) and 'id' in d and isinstance(d.get('data'), dict): out[d['id'].split('/')[-1]] = d['data']
    return out
B = R.load(a.work); day = B['day']; now = R.now(); W = lambda f: os.path.join(a.work, f); ODDS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'odds.json')))
if day != now.astimezone(R.ET).strftime('%Y-%m-%d'): stop(f'built.pkl is for {day}, not today: run record.py start again')
rec = list(docs(a.results).values()); f = lambda k: [r[k] for r in rec if r.get(k) is not None]; both = [r for r in rec if r.get('brier_book_at_lock') is not None and r.get('brier_mine') is not None]
bets = [r for r in rec if r.get('test_bet_result') in ('won', 'lost')]
doc = dict(date=day, made_at=R.utc(now), made_text=R.clock(now), games=[], players=[], notes=[], record=dict(games=len(rec), days=len({r['date'] for r in rec}), mine=sum(f('my_right')), book=sum(r['book_right'] for r in both), book_games=len(both), brier_mine=round(sum(r['brier_mine'] for r in both)/len(both), 4), brier_book=round(sum(r['brier_book_at_lock'] for r in both)/len(both), 4), bets_won=sum(r['test_bet_result'] == 'won' for r in bets), bets_lost=sum(r['test_bet_result'] == 'lost' for r in bets), bets_profit=round(sum(r.get('test_bet_profit') or 0 for r in bets))) if both else None)
def ranges(f):
    M = ODDS['margins']; i = min(f/ODDS['margin_step'], len(M)-1); p = int(i); q = min(p+1, len(M)-1); w = i-p; return {n: round(100*((1-w)*M[p][k]+w*M[q][k]), 1) for k, n in enumerate(ODDS['names'])}
def chances(mu):
    """Chance of 1 or more, 2 or more ... 50 or more points for a player projected at mu."""
    mu = max(float(mu), .5); v = ODDS['var']; sd = max(v[0]+v[1]*mu+v[2]*mu*mu, 4)**.5; s = next(ODDS['shape'][i] for i, (lo, hi) in enumerate(ODDS['buckets']) if lo <= mu < hi); q = np.linspace(0, 1, len(s)); return [int(round(100*(1-np.interp((k-.5-mu)/sd, s, q)))) for k in range(1, 51)]
def waits(B, rep, t, x, now):
    """Each unsettled rotation player: the pick's chance if he plays and if he sits. Only news that swings it by 5 points or more: on 2,949 games since Oct 2023, smaller news did not change how many winners came in."""
    c0 = {r.game_id: float(r.chance) for r in t.itertuples()}; go = {r.game_id for r in t.itertuples() if R.tip_of(r) > now}; out = {}
    for p in x[x.game_id.isin(go) & x.status.isin(['Q', 'D', 'P']) & (x.usual >= 12)].itertuples():
        c = []
        for s in 'AO': q = copy.deepcopy(rep); q[p.team][p.a] = s; u, _ = model.with_report(B, q); c.append(float(u.chance[u.game_id == p.game_id].iloc[0]))
        side = c0[p.game_id] > .5; c = [100*(v if side else 1-v) for v in c]; w = float(p.will_play); move = 2*w*(1-w)*abs(c[0]-c[1])
        if abs(c[0]-c[1]) >= 5 and move >= .6: out.setdefault(p.game_id, []).append(dict(team=R.AB[p.team], name=p.name, status=dict(Q='questionable', D='doubtful', P='probable')[p.status], plays=round(100*w), if_in=round(c[0], 1), if_out=round(c[1], 1), move=round(move, 2)))
    for v in out.values(): v.sort(key=lambda z: -z['move'])
    return out
def who_to_watch(B, rep):
    try: return REST.watch(B, rep, a.work, R, model)
    except Exception as e: print('note: could not work out who to watch on the teams that have not filed:', repr(e)[:200]); return {}      # an extra: never stops the sheet
def save():
    s = json.dumps(doc, ensure_ascii=False, separators=(',', ':'), allow_nan=False); open(a.out, 'w', encoding='utf-8').write(s); print(f"SHEET {day} | {len(doc['games'])} games, {len(doc['players'])} players, {len(s)//1024} KB -> {os.path.abspath(a.out)}\nSAVE AS sheets/{day}")
if B['games'] is None: doc['notes'].append('No NBA games today.'); save(); sys.exit(0)
g = B['games']; playing = set(g.home) | set(g.away); names = R.Names(B['S'])
if not os.path.exists(W('report.txt')): stop('report.txt is missing: the sheet is not made without injuries')
head, rep, unknown, seen = R.read_report(W('report.txt'), names, playing, day)
if unknown: print('listed but no minutes on record this season (no effect):', '; '.join(unknown))
lines, warn, when = R.read_lines(W('lines.txt'), g) if os.path.exists(W('lines.txt')) else ({}, ['no DraftKings lines were read'], None); [print('note:', w) for w in warn]
fd, fdwhen = {}, None
if os.path.exists(W('fanduel.txt')):
    q = [z.strip() for z in open(W('fanduel.txt'), encoding='utf-8') if z.strip()]; fdwhen = q[0]
    for z in q[1:]:
        c = [v.strip() for v in z.split(',')]; t = R.team(c[0])
        if t is None or t not in playing or len(c) != 3: stop(f'fanduel.txt line not understood: {z}')
        fd[t] = (R.num(c[1]), R.num(c[2]))
t, x = model.with_report(B, rep); wait = waits(B, rep, t, x, now); late = LATE.chances(B, rep, 'am' if now.astimezone(R.ET).hour < 14 else 'pm5'); old = docs(a.prior).get(day) or {}; watch = who_to_watch(B, rep); og = {v['id']: v for v in old.get('games', [])}; lock = docs(a.morning)
r1 = lambda v: round(float(v), 1); pc = lambda v: round(100*float(v), 1); full = {k: v[2] for k, v in R.TEAMS.items()}
for r in t.sort_values(['tip', 'game_id']).itertuples():
    gid = f'{R.AB[r.away]}-{R.AB[r.home]}'; tip = R.tip_of(r)
    if tip <= now:                                    # started: keep what the sheet said before tip, never a later number
        if gid in og: doc['games'].append({**og[gid], 'started': True}); doc['players'] += [p for p in old['players'] if p['game'] == gid]
        else: doc['notes'].append(f'{R.NICK[r.away]} at {R.NICK[r.home]} had already started, so it has no numbers.')
        continue
    L = lines.get(r.game_id, {}); home = r.chance > .5; m = float(r.mine) if home else -float(r.mine); T = r.home if home else r.away
    d = dict(id=gid, away=R.AB[r.away], home=R.AB[r.home], away_name=R.NICK[r.away], home_name=R.NICK[r.home], tip=R.utc(tip), tip_text=R.clock(tip), pick=R.AB[T], pick_name=R.NICK[T], chance=pc(max(r.chance, 1-r.chance)), by=r1(m), away_pts=round(float(r.away_pts)), home_pts=round(float(r.home_pts)), total=r1(r.total), ranges=ranges(m), wait=wait.get(r.game_id, []), late=round(100*late.get(r.game_id, 0.), 1))
    if d['away_pts'] == d['home_pts']: d['home_pts' if home else 'away_pts'] += 1
    mh, ma = R.implied(L.get('moneyline_home')), R.implied(L.get('moneyline_away')); s = 1 if home else -1
    if L: d['dk'] = {k: v for k, v in dict(spread=None if L.get('line_home') is None else s*L['line_home'], spread_price=L.get('line_home_price' if home else 'line_away_price'), win=L.get('moneyline_home' if home else 'moneyline_away'), total=L.get('total_line'), chance=pc((mh if home else ma)/(mh+ma)) if mh and ma else None).items() if v is not None}
    if T in fd: d['fd'] = dict(spread=fd[T][0], spread_price=fd[T][1])
    else:
        o = r.away if home else r.home
        if o in fd: d['fd'] = dict(spread=-fd[o][0])   # only the other side's price was read
    q = lock.get(f'{day}-{gid}')
    if q: d['morning'] = dict(pick=q['pick'], chance=q['pick_win_pct'])
    z = x[x.game_id == r.game_id]; big = lambda s: [dict(team=R.AB[p.team], name=p.name) for p in z[z.status.isin(s) & (z.avg_pts >= 8)].sort_values('avg_pts', ascending=False).itertuples()]
    d['out'], d['maybe'] = big(['O', 'D']), big(['Q']); d['not_reported'] = [R.AB[k] for k in (r.away, r.home) if rep.get(k) is None]; d['may_sit'] = [dict(team=R.AB[k], **w) for k in (r.away, r.home) for w in watch.get(k, [])]; doc['games'].append(d)
    for q in (r.away, r.home):
        for p in z[(z.team == q) & (z.will_play >= .4) & (z.if_plays >= 18)].sort_values('pts', ascending=False).itertuples(): doc['players'].append(dict(game=gid, team=R.AB[q], name=p.name, min=round(float(p.if_plays)), pts=r1(p.pts), lo=int(p.lo), hi=int(p.hi), reb=r1(p.reb), ast=r1(p.ast), c=chances(p.pts), **({'maybe': 1} if p.status == 'Q' else {})))
doc['injuries_text'] = open(W('sources.txt'), encoding='utf-8').read().strip() if os.path.exists(W('sources.txt')) else head
doc['lines_text'], doc['fanduel_text'] = when, fdwhen
for d in doc['games']: print(f"  {d['id']:9s} {d['tip_text']:>8s} {d['pick_name']} {d['chance']}% by {d['by']} {d['away_pts']}-{d['home_pts']} | DK {d.get('dk')} | FD {d.get('fd')} | out {[p['name'] for p in d['out']]} | wait {[(w['name'], w['if_in'], w['if_out']) for w in d.get('wait', [])]} | late news {d.get('late', '-')}% | not filed {d.get('not_reported', [])} | watch {[(w['name'], w['chance']) for w in d.get('may_sit', [])]}")
save()
