"""The adaptive trial, run beside the live engine.

python3 trial.py run ENGINE WORK OUT [--prior FILE]     today's games from WORK/built.pkl and WORK/report.txt -> one document, engine and trial side by side
python3 trial.py score ENGINE WORK OUTDIR FILE [FILE]          FILE: what db_list saved for the collections "trial" and "trial_results"; scores days that are over -> one document a day
Pretend money only. Nothing here changes the engine or its record."""
import sys, os, json, pickle, argparse
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import adaptive as A


def saved(path):
    out = {}
    for q in (open(path, encoding='utf-8') if path and os.path.exists(path) else []):
        try: d = json.loads(q)
        except ValueError: continue
        if isinstance(d, dict) and 'id' in d and isinstance(d.get('data'), dict): out[d['id'].split('/')[-1]] = d['data']
    return out


def state():
    z = np.load(os.path.join(HERE, 'trial_state.npz')); st = A.new_state(); st['ids'] = {int(a): i for i, a in enumerate(z['ids'])}
    for k in ('W', 'S', 'last', 'career', 'first', 'zone', 'cs', 'cn', 'cl'): st[k] = z[k].astype(float).copy()
    return st


def zones(plays):
    f = plays[(plays.is_field_goal == True) & plays.athlete_id_1.notna()].copy(); d = f.shot_distance.fillna(0).clip(0, 40); made = f.scoring_play == True; t = f.text.astype(str).str.contains('three point|3-pt', case=False, regex=True)
    three = np.where(made, f.score_value == 3, t | (d >= 23.5) | ((f.points_attempted == 3) if 'points_attempted' in f else False)); f['z'] = np.where(three, 3, np.where(d <= 4, 0, np.where(d <= 13, 1, 2))); f['a'] = f.athlete_id_1.astype('int64'); f['pt'] = np.where(made, np.where(three, 3, 2), 0)
    return f.groupby(['game_id', 'a', 'z']).pt.agg(['size', 'sum']).reset_index()


def season_rows(S, model, tuned):
    """Every roster row of this season, today's included, with what each player did in the games already played."""
    g = S.g; x = model.walk(g, S.box); gi = g.set_index('game_id'); b = S.box.set_index(['game_id', 'a']); b = b[~b.index.duplicated()]; at = pd.MultiIndex.from_arrays([x.game_id, x.a]); same = b.team.reindex(at).values == x.team.values; look = lambda v: np.where(same, v.reindex(at).fillna(0).values, 0.)
    x['played'] = look(b.mins); x['on'] = (x.played > 0) | (look(b.coach.astype(float)) > 0); x['sP'], x['sR'], x['sA'] = look(b.points), look(b.offensive_rebounds+b.defensive_rebounds), look(b.assists); x['use'] = look(b.field_goals_attempted+.44*b.free_throws_attempted+b.turnovers)
    pos = S.box.drop_duplicates('a', keep='last').set_index('a').pos; x['pos'] = [tuned.GROUP.get(p, 1) for p in x.a.map(pos)]; home = x.game_id.map(gi.home).values; x['opp'] = np.where(x.team.values == home, x.game_id.map(gi.away).values, home); x['date'] = x.game_id.map(gi.date); x['season'] = model.SEASON
    z = zones(S.plays)
    for k in range(4): q = z[z.z == k].set_index(['game_id', 'a']); x[f'z{k}'] = q['size'].reindex(at).fillna(0).values; x[f'p{k}'] = q['sum'].reindex(at).fillna(0).values
    x['e'], x['if_plays'] = 0., 0.; return x


def forecast(B, t, y, model, tuned):
    """t, y: the live engine's games and players with tonight's report already in. Returns y with the trial's points, rebounds, assists and his own spread."""
    S = B['S']; x = season_rows(S, model, tuned); y = y.reset_index(drop=True).copy(); key = {k: i for i, k in enumerate(zip(y.game_id, y.team, y.a))}; hit = np.array([key.get(k, -1) for k in zip(x.game_id, x.team, x.a)]); tonight = hit >= 0; x.loc[tonight, 'e'] = y.e.values[hit[tonight]]; x.loc[tonight, 'if_plays'] = y.if_plays.values[hit[tonight]]; x.loc[tonight, 'on'] = y.will_play.values[hit[tonight]] >= .4
    x['on'] = x.on.astype(bool); x['r_'] = hit; x = x.sort_values(['date', 'game_id', 'team', 'a'], kind='stable').reset_index(drop=True); want = ((x.r_ >= 0) & (x.if_plays >= 8) & x.on).values; F = A.walk(x, state(), want); r = x.r_.values[want]; F = F[want].reset_index(drop=True); q = y.iloc[r].reset_index(drop=True)
    gi = t.set_index('game_id'); q['homef'] = (q.game_id.map(gi.home) == q.team).astype(float); q['team_pts'] = np.where(q.homef == 1, q.game_id.map(gi.home_pts), q.game_id.map(gi.away_pts)); q['k'] = q.pts/np.maximum(q.if_plays*q.rp, 1e-9); z = np.load(os.path.join(HERE, 'trial_trees.npz'))
    for s, c in (('P', 'pts'), ('R', 'reb'), ('A', 'ast')): q['t_'+c] = np.maximum(q[c]+A.Trees(z, s)(A.table(q, F, s).values), 0.)
    q['own_v'] = F.own_v.values; return q, F


def run(a):
    sys.path.insert(0, a.engine); import record as R, model, tuned
    B = R.load(a.work); now = R.now(); day = B['day']; old = saved(a.prior).get(day) or {}; doc = dict(date=day, made_at=R.utc(now), made_text=R.clock(now), version='Adaptive trial, frozen Dec 30, 2026', players=[p for p in old.get('players', [])])
    if B['games'] is not None:
        g = B['games']; playing = set(g.home) | set(g.away); _, rep, _, _ = R.read_report(os.path.join(a.work, 'report.txt'), R.Names(B['S']), playing, day); t, y = model.with_report(B, rep); q, _ = forecast(B, t, y, model, tuned); tip = {r.game_id: R.tip_of(r) for r in t.itertuples()}; tag = {r.game_id: f'{R.AB[r.away]}-{R.AB[r.home]}' for r in t.itertuples()}; go = {k for k, v in tip.items() if v > now}; keep = {tag[k] for k in tip if k not in go}; doc['players'] = [p for p in doc['players'] if p['game'] in keep]; r1 = lambda v: round(float(v), 2)
        for p in q[q.game_id.isin(go) & (q.will_play >= .4) & (q.if_plays >= 18)].itertuples(): doc['players'].append(dict(game=tag[p.game_id], gid=int(p.game_id), a=int(p.a), team=R.AB[p.team], name=p.name, min=r1(p.if_plays), pts=r1(p.pts), reb=r1(p.reb), ast=r1(p.ast), t_pts=r1(p.t_pts), t_reb=r1(p.t_reb), t_ast=r1(p.t_ast), v=r1(p.own_v)))
    json.dump(doc, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'), allow_nan=False); print(f"TRIAL {day}: {len(doc['players'])} players -> {os.path.abspath(a.out)}\nSAVE AS trial/{day}")


FIRST, END = 6000, '2027-04-11'


def ranged(T, z, c='pts'):
    """The trial's gain on points and its range. Whole nights are the unit, the widest of the ways tried, so players who share a game or a night don't count as separate evidence."""
    n = np.array([d['n'] for d in T], float); g = np.array([d[c+'_engine']-d[c+'_trial'] for d in T], float); k = len(T); m = g.sum()/n.sum(); se = (((g-m*n)**2).sum()*k/(k-1))**.5/n.sum(); t = z+(z**3+z)/(4*(k-1)); return m, m-t*se, m+t*se


def verdict(tot):
    """Two looks, fixed on Dec 30, 2026, before the first live night: 6,000 player games with a 99% range, and the end of the regular season with a 96% range. Together, luck fools them about 1 time in 20."""
    T = sorted(tot, key=lambda d: d['date']); n = np.cumsum([d['n'] for d in T]); say = lambda h, q, z, w: (lambda m, lo, hi: f"\n{h}: {sum(d['n'] for d in q)} player games, gain on points {m:+.3f} a player, {w} range {lo:+.3f} to {hi:+.3f}: "+('the trial is ahead' if lo > 0 else 'the engine is ahead' if hi < 0 else 'no clear winner'))(*ranged(q, z)); out = ''
    if len(T) >= 10: m, lo, hi = ranged(T, 1.96); out += f" | so far {m:+.3f} a player, 95% range {lo:+.3f} to {hi:+.3f}"
    k = int(np.searchsorted(n, FIRST)); over = T[-1]['date'] >= END
    if k < len(T): out += say(f"FIRST LOOK, through {T[k]['date']}", T[:k+1], 2.576, '99%')
    if over: out += say('LAST LOOK, regular season over', T, 2.054, '96%')
    return out if over or k < len(T) else out+f' | too early to judge: the first look comes at {FIRST:,} player games, about the end of February, and the last when the regular season ends April 11'


def score(a):
    B = pickle.load(open(os.path.join(a.work, 'built.pkl'), 'rb')); S = B['S']; b = S.box.set_index(['game_id', 'a']); b = b[~b.index.duplicated()]; have = {}
    for f in a.files: have.update({('r', k) if 'n' in d else ('t', k): d for k, d in saved(f).items()})
    os.makedirs(a.out, exist_ok=True); done = {k for t, k in have if t == 'r'}; final = set(S.past.game_id); calls = []
    for (t, k), d in sorted(have.items()):
        if t == 'r' or k in done or k >= B['day'] or not d.get('players'): continue
        if any(p['gid'] not in final for p in d['players']) and (pd.Timestamp(B['day'])-pd.Timestamp(k)).days < 3: print(f'{k}: waiting, not every game is in the data yet'); continue      # after three days a missing game was postponed
        rows = [(p, b.loc[(p['gid'], p['a'])]) for p in d['players'] if p['gid'] in final and (p['gid'], p['a']) in b.index]; rows = [(p, r) for p, r in rows if r.mins > 0]
        if not rows: continue
        out = dict(date=k, n=len(rows), games=len({p['gid'] for p, _ in rows}))
        for c, f in (('pts', lambda r: r.points), ('reb', lambda r: r.offensive_rebounds+r.defensive_rebounds), ('ast', lambda r: r.assists)): e = np.array([abs(p[c]-f(r)) for p, r in rows]); q = np.array([abs(p['t_'+c]-f(r)) for p, r in rows]); out[c+'_engine'], out[c+'_trial'] = round(float(e.sum()), 3), round(float(q.sum()), 3); out[c+'_closer'] = int((q < e).sum())
        fn = os.path.abspath(os.path.join(a.out, f'{k}.json')); json.dump(out, open(fn, 'w'), separators=(',', ':')); calls.append(dict(op='set', path=f'trial_results/{k}', file_path=fn)); print(f"{k}: {len(rows)} players | points miss engine {out['pts_engine']/len(rows):.2f}, trial {out['pts_trial']/len(rows):.2f}, trial closer on {out['pts_closer']}")
    print('SAVE THESE\n'+json.dumps(calls) if calls else 'NOTHING TO SCORE'); tot = [d for (t, _), d in have.items() if t == 'r']+[json.load(open(c['file_path'])) for c in calls]; n = sum(d['n'] for d in tot)
    if n: print(f"LIVE SO FAR: {n} player games, {len(tot)} nights | average miss, engine then trial: points {sum(d['pts_engine'] for d in tot)/n:.3f} {sum(d['pts_trial'] for d in tot)/n:.3f}, rebounds {sum(d['reb_engine'] for d in tot)/n:.3f} {sum(d['reb_trial'] for d in tot)/n:.3f}, assists {sum(d['ast_engine'] for d in tot)/n:.3f} {sum(d['ast_trial'] for d in tot)/n:.3f}"+verdict(tot))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); s = ap.add_subparsers(dest='cmd', required=True); r = s.add_parser('run'); r.add_argument('engine'); r.add_argument('work'); r.add_argument('out'); r.add_argument('--prior'); r.set_defaults(f=run); c = s.add_parser('score'); c.add_argument('engine'); c.add_argument('work'); c.add_argument('out'); c.add_argument('files', nargs='+'); c.set_defaults(f=score); a = ap.parse_args()
    sys.path.insert(0, a.engine)
    a.f(a)
