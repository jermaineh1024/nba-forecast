"""Why last night's games and players landed away from my numbers. One document a night, so any pattern can be tested later. Built Dec 30, 2026. Changes no forecast.

python3 why.py score ENGINE WORK OUTDIR FILE [FILE ...]      FILE: what db_list saved for the collections "sheets", "trial" and "why"

A player's miss is split into three parts that add up to it: minutes he played beyond what I expected, shots he took beyond what goes with those minutes, and shots falling beyond
his own season rate. A game's miss is split into threes falling, twos falling, free throws falling, turnovers and offensive rebounds, each against that team's own season, and the rest.
The point values were learned on Oct 2012 to Apr 2023.

What 15 seasons say about these parts (tested Dec 30, 2026, on 50,596 player games and 3,562 games since Oct 2023):
- Players: 43% of the miss is shots falling or not, 36% is shots taken, 21% is minutes. Only shots taken says anything about his next game, about 5 cents on the dollar, too little to move a number.
- Games: about half of the miss is threes falling or not and a quarter is twos. No part carries into the team's next game.
So a hot or cold night is never a reason to move the next number, and it isn't "due" to end either. Pretend money only."""
import sys, os, json, argparse
import numpy as np, pandas as pd
COL = {'field_goals_made': 'fgm', 'field_goals_attempted': 'fga', 'three_point_field_goals_made': 'tpm', 'three_point_field_goals_attempted': 'tpa', 'free_throws_made': 'ftm', 'free_throws_attempted': 'fta', 'offensive_rebounds': 'orb', 'turnovers': 'tov'}
PART = ['threes', 'twos', 'free throws', 'turnovers', 'offensive rebounds']; WORTH = np.array([.830, .765, .813, .833, .824]); HOME = np.array([.742, 1.290, .055, .119, .174])     # what each is worth on the scoreboard, and what playing at home usually adds
NAME = {'threes': 'threes falling or not', 'twos': 'two-point shots falling or not', 'free throws': 'free throws falling or not', 'turnovers': 'turnovers', 'offensive rebounds': 'offensive rebounds'}
SAY = {'minutes': ('extra minutes', 'fewer minutes'), 'shots taken': ('more shots than usual', 'fewer shots than usual'), 'shots falling': ('shots falling', 'shots not falling')}


def teams(box, past):
    """Every finished game of the season from the home side: how far each part was from that team's own season before the game."""
    b = box[box.mins > 0].rename(columns=COL); T = b.groupby(['game_id', 'team'])[list(COL.values())].sum().reset_index().merge(past[['game_id', 'date']], on='game_id').sort_values(['date', 'game_id', 'team'], kind='stable').reset_index(drop=True); T['two'], T['twm'] = T.fga-T.tpa, T.fgm-T.tpm; G = T.groupby('team')
    def luck(made, att, k): lg = T[made].sum()/T[att].sum(); return T[made]-T[att]*(G[made].cumsum()-T[made]+k*lg)/(G[att].cumsum()-T[att]+k)
    def gap(c): return T[c]-(G[c].cumsum()-T[c]+8*T[c].mean())/(G.cumcount()+8)
    T['p0'], T['p1'], T['p2'], T['p3'], T['p4'] = 3*luck('tpm', 'tpa', 700), 2*luck('twm', 'two', 500), luck('ftm', 'fta', 300), -gap('tov'), gap('orb'); P = [f'p{i}' for i in range(5)]
    z = past.merge(T[['game_id', 'team']+P], left_on=['game_id', 'home'], right_on=['game_id', 'team']).merge(T[['game_id', 'team']+P], left_on=['game_id', 'away'], right_on=['game_id', 'team'], suffixes=('', '_v'))
    for p in P: z[p] = z[p]-z[p+'_v']
    return (z.set_index('game_id')[P]-HOME)*WORTH


def players(box, past):
    """Each player game with his points for every shot used (a trip to the line counts .44 a free throw) this season before that game."""
    b = box[box.mins > 0].drop_duplicates(['game_id', 'a']).merge(past[['game_id', 'date']], on='game_id').sort_values(['date', 'game_id'], kind='stable'); b['att'] = b.field_goals_attempted+.44*b.free_throws_attempted; G = b.groupby('a'); b['worth'] = (G.points.cumsum()-b.points+60*1.13)/(G.att.cumsum()-b.att+60)
    return b.set_index(['game_id', 'a'])[['name', 'mins', 'points', 'att', 'worth']]


def split(my_min, my_pts, r): rate = my_pts/max(my_min, 1.); return (r.mins-my_min)*rate, (r.att-rate/r.worth*r.mins)*r.worth, r.points-r.att*r.worth


def saved(path):
    out = {}
    for q in (open(path, encoding='utf-8') if path and os.path.exists(path) else []):
        try: d = json.loads(q)
        except ValueError: continue
        if isinstance(d, dict) and 'id' in d and isinstance(d.get('data'), dict): out[d['id'].split('/')[-1]] = d['data']
    return out


def words(v):
    top = sorted(((k, x) for k, x in v.items() if abs(x) >= 1), key=lambda q: -abs(q[1])); return ', '.join(f'{x:+.0f} {SAY[k][x < 0]}' for k, x in top) or 'nothing stands out'


def score(a):
    sys.path.insert(0, a.engine); import record as R
    B = R.load(a.work); S = B['S']; sheets, trial, done = {}, {}, {}
    for f in a.files:
        for k, d in saved(f).items(): (done if 'sums' in d else sheets if 'record' in d or 'injuries_text' in d else trial)[k] = d
    os.makedirs(a.out, exist_ok=True); T = teams(S.box, S.past); P = players(S.box, S.past); past = S.past.set_index('game_id'); calls = []
    for day in sorted(sheets):
        if day in done or day >= B['day'] or not sheets[day].get('games'): continue
        at = {f'{R.AB[r.away]}-{R.AB[r.home]}': r.Index for r in past[past.date == pd.Timestamp(day)].itertuples()}; G = [g for g in sheets[day]['games'] if g['id'] in at and at[g['id']] in T.index]
        if len(G) < len(sheets[day]['games']) and (pd.Timestamp(B['day'])-pd.Timestamp(day)).days < 3: print(f'{day}: waiting, not every game is in the data yet'); continue
        if not G: continue
        games, rows, sat = [], [], []
        for g in G:
            i = at[g['id']]; mine = g['by'] if g['pick'] == g['home'] else -g['by']; was = int(past.hs[i]-past.as_[i]); v = T.loc[i].values; miss = was-mine; games.append(dict(id=g['id'], gid=int(i), mine=round(float(mine), 1), was=was, miss=round(float(miss), 1), right=(was > 0) == (mine > 0), normal_threes_other_side_wins=bool((was-v[0] > 0) != (was > 0)), **{k: round(float(x), 1) for k, x in zip(PART, v)}, rest=round(float(miss-v.sum()), 1)))
        for q in trial.get(day, {}).get('players', []):
            if q['game'] not in at: continue
            if (q['gid'], q['a']) not in P.index: sat.append(q['name']); continue
            r = P.loc[(q['gid'], q['a'])]; m, s, f = split(q['min'], q['pts'], r); rows.append(dict(gid=q['gid'], a=q['a'], name=q['name'], team=q['team'], my_min=q['min'], my_pts=q['pts'], min=int(r.mins), pts=int(r.points), **{'minutes': round(float(m), 1), 'shots taken': round(float(s), 1), 'shots falling': round(float(f), 1)}))
        z = lambda L, K: dict(n=len(L), size=round(sum(abs(q['miss'] if 'miss' in q else q['pts']-q['my_pts']) for q in L), 1), sq=round(sum((q['miss'] if 'miss' in q else q['pts']-q['my_pts'])**2 for q in L), 1), **{k: round(sum(q[k]*(q['miss'] if 'miss' in q else q['pts']-q['my_pts']) for q in L), 1) for k in K})
        d = dict(date=day, numbers_made=sheets[day].get('made_at'), games=games, players=rows, projected_but_did_not_play=sat, sums=dict(games=z(games, PART+['rest']), players=z(rows, SAY))); done[day] = d; fn = os.path.abspath(os.path.join(a.out, f'why_{day}.json')); json.dump(d, open(fn, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'), allow_nan=False); calls.append(dict(op='set', path=f'why/{day}', file_path=fn))
        print(f"WHY {day}: {sum(g['right'] for g in games)} of {len(games)} winners right, {sum(g['normal_threes_other_side_wins'] for g in games)} would have gone the other way with both teams' usual shooting on threes")
        g = max(games, key=lambda q: abs(q['miss'])); h, v = g['id'].split('-')[::-1]; k = max(PART+['rest'], key=lambda c: g[c]*np.sign(g['miss'])); w = lambda x: f"{h if x > 0 else v} by {abs(x):g}"; print(f"  biggest game miss: {g['id']}, {w(g['was'])} against my {w(g['mine'])}. {'Shooting, turnovers and rebounds do not explain most of it' if k == 'rest' else 'Biggest reason: '+NAME[k]+f', worth about {abs(g[k]):.0f} points'}")
        for q in sorted(rows, key=lambda q: -abs(q['pts']-q['my_pts']))[:3]: print(f"  {q['name']} {q['pts']} against my {q['my_pts']:.0f}: {words({c: q[c] for c in SAY})}")
        if sat: print('  projected to play and did not: '+', '.join(sat))
    print('SAVE THESE\n'+json.dumps(calls) if calls else 'NOTHING NEW TO EXPLAIN'); D = [d['sums'] for d in done.values()]
    if D:
        t = lambda s, k: sum(d[s].get(k, 0) for d in D); f = lambda s, K: ', '.join(f"{k} {100*t(s, k)/max(t(s, 'sq'), 1e-9):.0f}%" for k in K); print(f"WHERE MY MISSES COME FROM SO FAR, {len(D)} nights: {t('players', 'n')} player games, off by {t('players', 'size')/max(t('players', 'n'), 1):.1f} points on average ({f('players', SAY)}); {t('games', 'n')} games, off by {t('games', 'size')/max(t('games', 'n'), 1):.1f} ({f('games', PART+['rest'])})")


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['score']); p.add_argument('engine'); p.add_argument('work'); p.add_argument('out'); p.add_argument('files', nargs='+'); score(p.parse_args())
