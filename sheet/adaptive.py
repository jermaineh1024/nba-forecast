"""The adaptive trial, Dec 30, 2026. Runs beside the live engine and never changes it.

What passed the inner check and is in here: rising and fading players, who is out and who picks up his shots, assists and rebounds,
trades and changed roles, what this defense allows. For the range: his own consistency.
What failed and is not: a separate speed of forgetting for each player, carrying his recent misses forward, and for the team
number old games weighed by how much they look like tonight.

walk() is the only place facts are made. The test on past seasons and the daily run both use it."""
import json, os
from collections import defaultdict
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); DAY0 = pd.Timestamp('2012-10-01')
FR = np.array([.358, .174, .077, .400])                # thin-record rates a minute: points, rebounds, assists, shots used
HALF = np.array([10., 30., 60., 240.]); STAT = ['points', 'rebounds', 'assists']; Z4 = np.array([10., 5., 5., 10.])
TREND = ['fast', 'mid_', 'now_', 'mass', 'mass30', 'career', 'years']
MATES = ['d_use', 'd_ast', 'd_reb', 'd_pts', 'p_n', 'miss_use', 'miss_ast', 'miss_reb', 'miss_min', 'lead_out', 'split', 'split_n', 'split_min', 'slowU']
ROLE = ['since', 'team_min', 'dm', 'starts_now']
FOE = ['foe', 'foe_zone', 'foeP', 'foeR', 'foeA']
BASE = ['ctl', 'if_plays', 'k', 'pos', 'homef', 'xm', 'axm', 'team_pts', 'slow', 'rate']
COLS = BASE+TREND+MATES+ROLE+FOE


def new_state(): return dict(ids={}, W=np.zeros((0, 4)), S=np.zeros((0, 4, 4)), last=np.zeros(0), career=np.zeros(0), first=np.zeros(0), zone=np.zeros((0, 4)), cs=np.zeros(0), cn=np.zeros(0), cl=np.zeros(0))


def grow(st, who, season):
    new = [int(a) for a in who if int(a) not in st['ids']]
    if not new: return
    n = len(st['ids']); k = len(new)
    for i, a in enumerate(new): st['ids'][a] = n+i
    pad = lambda v, f=0.: np.concatenate([v, np.full((k,)+v.shape[1:], f)])
    for c in ('W', 'S', 'last', 'career', 'cs', 'cn', 'cl'): st[c] = pad(st[c])
    st['first'] = pad(st['first'], season); st['zone'] = np.concatenate([st['zone'], np.tile(Z4, (k, 1))])


def var_curve(mu): mu = np.maximum(mu, .5); return np.maximum(1.93+3.21*mu-.030*mu**2, 4.)


class Pairs:
    """For one team this season: each player's points, rebounds and assists above his usual rate, with each teammate active and with him out."""
    def __init__(s): s.ix = {}; s.A = np.zeros((40, 40, 2, 5))
    def id(s, v):
        for q in v: s.ix.setdefault(int(q), len(s.ix))
        while len(s.ix) > len(s.A): L = len(s.A); B = np.zeros((2*L, 2*L, 2, 5)); B[:L, :L] = s.A; s.A = B
        return np.array([s.ix[int(q)] for q in v])


def walk(x, st, want):
    """x: one season's rows in date order (one a player a team game): game_id, date, season, team, opp, a, pos, usual, on, played, sP, sR, sA, use, z0..z3, and for wanted rows e and if_plays.
    want: rows that need facts. st: running totals from earlier seasons, updated in place. Facts are read before the day's games are added."""
    n = len(x); season = int(x.season.iloc[0]); grow(st, pd.unique(x.a), season); ids = x.a.map(st['ids']).values; day = (x.date-DAY0).dt.days.values.astype(float); a, team, opp, pos, us, on, m = (x[c].values for c in ('a', 'team', 'opp', 'pos', 'usual', 'on', 'played')); on = on.astype(bool); m = m.astype(float)
    Y = x[['sP', 'sR', 'sA', 'use']].values.astype(float); Zn = x[['z0', 'z1', 'z2', 'z3']].values.astype(float); Zp = x[['p0', 'p1', 'p2', 'p3']].values.astype(float); e, ip = x.e.values.astype(float), x.if_plays.values.astype(float); want = np.asarray(want, bool)
    names = ['qP', 'qR', 'qA', 'midP', 'midR', 'midA', 'midU', 'slowP', 'slowR', 'slowA', 'slowU', 'mass', 'mass30', 'career', 'years', 'since', 'team_min', 'd_use', 'd_ast', 'd_reb', 'd_pts', 'p_n', 'miss_use', 'miss_ast', 'miss_reb', 'miss_min', 'lead_out', 'split_P', 'split_R', 'split_A', 'split_n', 'split_min', 'foeP', 'foeR', 'foeA', 'foe_zone', 'own_v']
    F = {k: np.full(n, np.nan) for k in names}; past = {}; stay = {}; pairs = defaultdict(Pairs); D = defaultdict(lambda: np.zeros((3, 4))); DZ = defaultdict(lambda: np.zeros((4, 3))); dl = {}; LZ = np.zeros((4, 3))
    slow, mid, quick = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4)); G = x.groupby(['date', 'game_id', 'team'], sort=False).indices; byday = defaultdict(list)
    for k, ix in G.items(): byday[k[0]].append(ix)
    for d_, groups in byday.items():
        d = day[groups[0][0]]
        for ix in groups:                              # rates as of this morning, for everyone on both rosters
            i = ids[ix]; f = .5**(np.maximum(d-st['last'][i], 0)[:, None]/HALF); W = st['W'][i]*f; S = st['S'][i]*f[:, :, None]
            sl = (S[:, 3]+100*FR)/(W[:, 3]+100)[:, None]; mi = (S[:, 2]+200*sl)/(W[:, 2]+200)[:, None]; qk = (S[:, 0]+200*sl)/(W[:, 0]+200)[:, None]; slow[ix], mid[ix], quick[ix] = sl, mi, qk
            F['mass'][ix], F['mass30'][ix], F['career'][ix], F['years'][ix] = W[:, 3], W[:, 1], st['career'][i], season-st['first'][i]; g_ = .5**((d-st['cl'][i])/1500); F['own_v'][ix] = (st['cs'][i]*g_+40)/(st['cn'][i]*g_+40)
        for ix in groups:                              # facts about tonight
            if not want[ix].any(): continue
            t, o = team[ix[0]], opp[ix[0]]; E = np.where(on[ix], e[ix], 0.); T = E.sum(); tot = (E[:, None]*mid[ix][:, [3, 2, 1, 0]]).sum(0); outs = np.flatnonzero(~on[ix] & (us[ix] >= 15)); u = us[ix][outs]; mo = mid[ix][outs]; big = outs[np.argsort(-(u*mo[:, 3]), kind='stable')][:4]; P = pairs[t]; pi = P.id(a[ix]); A = P.A; lead = int(np.argmax(us[ix]*mid[ix][:, 2])); lead_out = float(not on[ix][lead]); dd = D.get(o); dz = DZ.get(o)
            for q, i in enumerate(ix):
                if not want[i] or not on[i]: continue
                c = (tot-E[q]*mid[i][[3, 2, 1, 0]])/max(T-E[q], 1.); h = past.get(a[i])
                if h is not None and h[4] > 0: F['d_use'][i], F['d_ast'][i], F['d_reb'][i], F['d_pts'][i] = c-h[:4]/h[4]; F['p_n'][i] = h[4]
                F['miss_use'][i], F['miss_ast'][i], F['miss_reb'][i], F['miss_min'][i] = (u*mo[:, 3]).sum(), (u*mo[:, 2]).sum(), (u*mo[:, 1]).sum(), u.sum(); F['lead_out'][i] = -1. if q == lead else lead_out; sp = np.zeros(3); sn = sm = 0.
                for j in big:
                    B = A[pi[q], pi[j]]
                    if B[0, 0] < 60: continue
                    sp += B[1, 1:4]/(B[1, 0]+250)-B[0, 1:4]/(B[0, 0]+250); sn += B[1, 4]; sm += B[1, 0]
                F['split_P'][i], F['split_R'][i], F['split_A'][i] = sp; F['split_n'][i], F['split_min'][i] = sn, sm; v = stay.get(a[i]); F['since'][i], F['team_min'][i] = v[1:] if v and v[0] == t else (0., 0.)
                if dd is not None: F['foeP'][i], F['foeR'][i], F['foeA'][i] = dd[pos[i], :3]/(dd[pos[i], 3]+600)*36
                if dz is not None and LZ[0, 2] > 100: mx = st['zone'][ids[i]]; mx = mx/mx.sum(); w = dz[0, 2]; F['foe_zone'][i] = (mx*((dz[:, 0]/max(w, .1))/(LZ[:, 0]/LZ[:, 2])-1)).sum()*w/(w+8)
        for ix in groups:                              # tonight's games are over: add them
            pl = ix[m[ix] > 0]
            if len(pl) < 5: continue
            t, o = team[ix[0]], opp[ix[0]]; M = m[pl].sum(); tot = (m[pl, None]*mid[pl][:, [3, 2, 1, 0]]).sum(0)
            for i in pl:
                c = (tot-m[i]*mid[i][[3, 2, 1, 0]])/max(M-m[i], 1.); h = past.get(a[i]); h = np.zeros(6) if h is None else h; f = .5**((d-h[5])/45) if h[4] > 0 else 0.; h[:5] = h[:5]*f+np.r_[c*m[i], m[i]]; h[5] = d; past[a[i]] = h; v = stay.get(a[i]); stay[a[i]] = (t, v[1]+1, v[2]+m[i]) if v and v[0] == t else (t, 1., m[i])
            P = pairs[t]; pi = P.id(a[ix]); r = np.column_stack([m[ix], Y[ix, :3]-slow[ix, :3]*m[ix, None], np.ones(len(ix))]); pp = np.flatnonzero(m[ix] > 0)
            for w, s in ((0, np.flatnonzero(on[ix])), (1, np.flatnonzero(~on[ix]))):
                if len(s): P.A[np.ix_(pi[pp], pi[s], [w])] += r[pp][:, None, None, :]
            f = .5**((d-dl.get(o, d))/60); D[o] *= f; DZ[o] *= f; dl[o] = d; q = Y[pl, :3]-mid[pl, :3]*m[pl, None]
            for p in range(3):
                s = pos[pl] == p
                if s.any(): D[o][p] += np.r_[q[s].sum(0), m[pl][s].sum()]
            z = np.column_stack([Zp[pl].sum(0), Zn[pl].sum(0), np.ones(4)]); DZ[o] += z; LZ += z
            i = ids[pl]; f = .5**(np.maximum(d-st['last'][i], 0)[:, None]/HALF); st['W'][i] = st['W'][i]*f+m[pl, None]; st['S'][i] = st['S'][i]*f[:, :, None]+Y[pl][:, None, :]; st['last'][i] = d; st['career'][i] += m[pl]; st['zone'][i] = st['zone'][i]*.98+Zn[pl]
            c0 = mid[pl, 0]*us[pl]; g_ = .5**((d-st['cl'][i])/1500); st['cs'][i] = st['cs'][i]*g_+np.minimum((Y[pl, 0]-c0)**2/var_curve(c0), 9.); st['cn'][i] = st['cn'][i]*g_+1; st['cl'][i] = d
    out = pd.DataFrame(F, index=x.index)
    for k, c in enumerate('PRAU'): out['slow'+c], out['mid'+c], out['q'+c] = slow[:, k], mid[:, k], quick[:, k]
    return out


def table(x, F, s):
    """The facts for one stat (P, R or A), named the same for all three."""
    k = 'PRA'.index(s); rate = x[['rp', 'rr', 'ra'][k]].values; lg = lambda v: np.log((v+.02)/(F['slow'+s].values+.02)); T = pd.DataFrame(dict(ctl=x[['pts', 'reb', 'ast'][k]].values, if_plays=x.if_plays.values, k=x.k.values, pos=x.pos.values, homef=x.homef.values, xm=x.xm.values, axm=np.abs(x.xm.values), team_pts=x.team_pts.values, slow=F['slow'+s].values, rate=rate, fast=lg(F['q'+s].values), mid_=lg(F['mid'+s].values), now_=lg(rate), split=F['split_'+s].values, foe=F['foe'+s].values, dm=x.if_plays.values-x.usual.values, starts_now=x.starts_now.values))
    for c in COLS:
        if c not in T: T[c] = F[c].values
    return T[COLS].astype(float)


class Trees:
    """Reads the learned trees and applies them with numpy only. Missing facts follow the side learned for them."""
    def __init__(self, z, name): self.f, self.t, self.l, self.r, self.v, self.root, self.nan = (z[f'{name}_{k}'] for k in ('feature', 'threshold', 'left', 'right', 'value', 'roots', 'nanleft'))
    def __call__(self, X):
        X = np.asarray(X, float); out = np.zeros(len(X)); rows = np.arange(len(X))
        for root in self.root:
            at = np.full(len(X), root, np.int64)
            while True:
                go = self.f[at] >= 0
                if not go.any(): break
                i = rows[go]; n = at[go]; v = X[i, self.f[n]]; left = np.where(np.isnan(v), self.nan[n], v <= self.t[n]); at[go] = np.where(left, self.l[n], self.r[n])
            out += self.v[at]
        return out
