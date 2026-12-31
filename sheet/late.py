"""The chance that news after this moment moves my margin by 4 or more points, for each game tonight. Added Dec 30, 2026.

Each regular has a chance to sit (by what the report says about him, whether he missed the last game, and how good he is) and a worth (my margin with him in,
minus my margin with him out). Those are added up over both teams. Relearned the evening of Dec 30, 2026, because the first version expected 175 such games where 131 came:
now each older season counts half as much as the next. Predicting each of the last three seasons from the ones before it, 2,025 games: expected 94, happened 90; games
given 11% had big news 11% of the time, given 19% had it 19%, given 31% had it 34%. Changes no forecast."""
import json, os
import numpy as np, pandas as pd
import model, tuned
RISK = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'risk.json'))); GRID = np.arange(-300, 301)*.1


def chances(B, rep, when):
    """when: 'am' for a morning report, 'pm5' from mid-afternoon on. Returns {game id: chance}."""
    K = RISK[when]; P, D = model.plans(); pl = D['plays_by_status']; Q = tuned.plan(); v0, v1 = Q['lineup_weights']; TT = tuned.Tuned(); x, reg = B['players'].reset_index(drop=True), B['regulars']; out = {}
    st = [None if rep.get(t, {}) is None else rep.get(t, {}).get(a, '') for t, a in zip(x.team, x.a)]; on = np.array([p0 if s is None else pl.get(s, 1.) for s, p0 in zip(st, x.on_list)], float); rows, ons, tag, who = [], [], [], []
    for (g, t), ix in x.groupby(['game_id', 'team'], sort=False).indices.items():
        r = rep.get(t, {}); at = {a: i for i, a in enumerate(x.a.values[ix])}
        for a, v in reg.value[t].items():
            s = '?' if r is None else r.get(a, ''); prev = 'played' if reg.missed[a] == 0 else 'missed'; size = int(np.digitize(v, [2, 5, 8])); p = K['rates'].get(f'{s}|{prev}|{size}', K['plain'].get(f'{s}|{prev}', .5)); who.append((g, t, v, p, a in at))
            if a in at:
                for z in (1., 0.): o = on[ix].copy(); o[at[a]] = z; rows.append(ix); ons.append(o); tag.append(np.full(len(ix), len(tag)))
    W = np.zeros(0)
    if rows: tag = np.concatenate(tag); y = x.iloc[np.concatenate(rows)].copy(); y['game_id'], y['team'] = tag, 0; e, _ = TT.expected(y, np.concatenate(ons)); W = np.bincount(tag, e/48*y.worth_per48.values)
    home = dict(zip(B['games'].game_id, B['games'].home)); n = 0; F = {}
    for g, t, v, p, known in who:
        w = v1*v
        if known: w += v0*(W[n]-W[n+1]); n += 2
        w = w if t == home[g] else -w; f = F.setdefault(g, np.eye(1, 601, 300)[0])
        if abs(w) >= .15 and .003 < p < .997: F[g] = (1-p)*np.roll(f, int(round(w*p*10)))+p*np.roll(f, int(round(-w*(1-p)*10)))
    for g in B['games'].game_id:
        f = F.get(g)
        if f is None: out[g] = 0.; continue
        m = (f*GRID).sum(); big = f[np.abs(GRID-m) >= 3.95].sum(); sd = (f*(GRID-m)**2).sum()**.5; out[g] = float(1/(1+np.exp(-(K['intercept']+K['coef'][0]*np.log(max(big, .002))+K['coef'][1]*np.log(max(sd, .1))))))
    return out
