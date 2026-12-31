"""Tuned minutes, added Dec 30, 2026 after the first night. Learned on games from Oct 2013 to Jan 16, 2023, checked on Oct 2023 to Dec 28, 2026.
What it adds: position, who just went out or came back at that position, how often he starts, his last two games, and how lopsided the game looks.
The method sealed on Dec 29 still runs beside it."""
import json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP = {'C': 2, 'PF': 1, 'F': 1, 'SF': 1, 'PG': 0, 'SG': 0, 'G': 0}
COLS = ['usual', 'mpg', 'last', 'streak', 'gp', 'b2b', 'base', 'starts_now', 'm1', 'm2', 'pos', 'vac_same', 'vac_oth', 'ret_same', 'ret_oth', 'tot_same', 'typ_same', 'tot_all', 'xm', 'axm']


def plan(): return json.load(open(os.path.join(HERE, 'tuned_plan.json')))


class Trees:
    """Reads the learned trees from trees.npz and applies them with numpy only."""
    def __init__(self, name, path=None):
        z = np.load(path or os.path.join(HERE, 'trees.npz')); self.f, self.t, self.l, self.r, self.v, self.root, self.start = (z[f'{name}_{k}'] for k in ('feature', 'threshold', 'left', 'right', 'value', 'roots', 'start'))

    def __call__(self, X):
        X = np.asarray(X, float); out = np.full(len(X), float(self.start[0])); rows = np.arange(len(X))
        for root in self.root:
            at = np.full(len(X), root, np.int64)
            while True:
                go = self.f[at] >= 0
                if not go.any(): break
                i = rows[go]; n = at[go]; at[go] = np.where(X[i, self.f[n]] <= self.t[n], self.l[n], self.r[n])
            out += self.v[at]
        return out


def history(x, active, started, played):
    """Walks each team's season in order. x: one row per player per team game (game_id, team, a, usual, pos, order), sorted by team, date, game. Adds how often he starts lately, his last two games' minutes, and the usual minutes his team has at his position."""
    n = len(x); starts, m1, m2, typ_same = np.zeros(n), np.full(n, np.nan), np.full(n, np.nan), np.zeros(n); a, us, ps, gid = x.a.values, x.usual.values, x.pos.values, x.game_id.values
    for ix in x.groupby(['season', 'team'], sort=False).indices.values():
        ix = np.sort(ix); cut = np.r_[np.flatnonzero(np.r_[True, gid[ix][1:] != gid[ix][:-1]]), len(ix)]; sf, one, two, typ, first = {}, {}, {}, np.zeros(3), True
        for c in range(len(cut)-1):
            j = ix[cut[c]:cut[c+1]]; on = active[j]; u = us[j]; p = ps[j]
            for q in range(3): m = p == q; typ_same[j[m]] = u[m & on].sum() if first else typ[q]
            for z in j: k = a[z]; starts[z] = sf.get(k, 0.); m1[z] = one.get(k, np.nan); m2[z] = two.get(k, np.nan)
            if not on.any(): continue                     # today's games have not been played
            for z in j:
                k = a[z]
                if active[z]: sf[k] = .8*sf.get(k, float(started[z]))+.2*float(started[z])
                if played[z] > 0: two[k] = one.get(k, played[z]); one[k] = played[z]
            now = np.array([u[(p == q) & on].sum() for q in range(3)]); typ = now if first else .85*typ+.15*now; first = False
    out = x.copy(); out['starts_now'], out['typ_same'] = starts, typ_same; out['m1'] = np.where(np.isnan(m1), us, m1); out['m2'] = np.where(np.isnan(m2), out.m1.values, m2); return out


def groups(x): return pd.factorize(x.game_id.values*100+x.team.values)[0]


def share(k, e): return e*(240/np.maximum(np.bincount(k, e, k.max()+1), 1e-9))[k]


def plain_spread(k, u, plays):
    n = k.max()+1; e = u*plays; top = plays*np.minimum(38, u+6)
    for _ in range(5): gap = 240-np.bincount(k, e, n); room = np.maximum(top-e, 0); q = np.bincount(k, room, n); e = e+np.where(gap[k] > 0, room*np.minimum(1, gap/np.maximum(q, 1e-9))[k], 0)
    return share(k, e)


def table(x, on):
    """The 20 facts about each player when the set `on` is treated as tonight's active list. His own row is always read as if he plays."""
    on = np.asarray(on, float); k = groups(x); K = k.max()+1; u, L = x.usual.values.astype(float), x['last'].values; kp = k*3+x.pos.values; S = lambda v, g, m: np.bincount(g, v, m)[g]; own = u*(1-on)
    same, al, vs, va, rs, ra = S(u*on, kp, 3*K), S(u*on, k, K), S(u*(1-on)*(L == 0), kp, 3*K), S(u*(1-on)*(L == 0), k, K), S(u*on*(L == 1), kp, 3*K), S(u*on*(L == 1), k, K)
    y = x[['usual', 'mpg', 'last', 'streak', 'gp', 'b2b', 'starts_now', 'm1', 'm2', 'pos', 'typ_same', 'xm']].astype(float).copy(); y['axm'] = y.xm.abs(); y['tot_same'], y['tot_all'] = same+own, al+own; y['vac_same'], y['vac_oth'] = vs-own*(L == 0), va-vs; y['ret_same'], y['ret_oth'] = rs+own*(L == 1), ra-rs
    y['base'] = np.where(on > 0, plain_spread(k, u, np.where(on > 0, x.ok.values, 0.)), np.minimum(38, u*1.02)); return y[COLS].values


def prepare(S, g, x, season, before_report):
    """This season's player rows with the extra facts, then today's rows only. x: rows from model.walk plus `ok` (chance an active player gets in) and `on_list` (10 a.m. chance he is active)."""
    b = S.box; where = pd.MultiIndex.from_arrays([b.game_id, b.a]); at = pd.MultiIndex.from_arrays([x.game_id, x.a]); look = lambda v: pd.Series(v, index=where).reindex(at)
    y = x.assign(season=season, date=x.game_id.map(g.set_index('game_id').date)); y['played_'] = np.where(look(b.team.values).values == y.team.values, look(b.mins.values).fillna(0).values, 0.); y['on_'] = (y.played_ > 0) | ((look(b.coach.values) == True).values & (look(b.team.values).values == y.team.values)); y['started_'] = (look(b.starter.values) == True).values
    where_he_plays = b.drop_duplicates('a', keep='last').set_index('a').pos; y['pos'] = [GROUP.get(p, 1) for p in y.a.map(where_he_plays)]
    y = y.sort_values(['season', 'team', 'date', 'game_id', 'a'], kind='stable'); y = history(y, y.on_.values, y.started_.values, y.played_.values); y = y[y.game_id.isin(before_report)].copy(); last = {}
    for r in S.past.itertuples(): last[r.home] = last[r.away] = r.date
    home = y.game_id.map(g.set_index('game_id').home) == y.team; y['b2b'] = [float(t in last and (S.day-last[t]).days == 1) for t in y.team]; y['xm'] = np.where(home, 1, -1)*y.game_id.map(before_report); return y.drop(columns=['season', 'date', 'played_', 'on_', 'started_'])


class Tuned:
    def __init__(self): self.minutes, self.minutes_started, self.sits, self.plan = Trees('minutes'), Trees('started'), Trees('sits'), plan()

    def expected(self, x, active, starter=None):
        """active: each player's chance to be on tonight's active list. Returns minutes counting that chance (each team adds up to 240), and the chance an active player never gets in."""
        active = np.asarray(active, float); X = table(x, active >= .5); m = self.minutes(X) if starter is None else self.minutes_started(np.column_stack([X, np.asarray(starter, float)])); sit = 1/(1+np.exp(-self.sits(X)))
        return share(groups(x), np.maximum(m, 0)*active), sit if starter is None else np.where(np.asarray(starter) == 1, 0., sit)
