"""The math behind every percentage on the picks sheet. Nothing here guesses: the numbers in picks.json were learned on past games and checked on newer ones."""
import json, math, os
import numpy as np
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__)); SET = json.load(open(os.path.join(HERE, 'picks_settings.json'))); ND = NormalDist()
STEPS = {'P': (5, 10, 15, 20, 25, 30, 35, 40), 'R': (4, 6, 8, 10, 12, 14), 'A': (4, 6, 8, 10, 12), 'T': (1, 2, 3, 4, 5)}   # the numbers both apps sell
TOP = {'P': 50, 'R': 20, 'A': 18, 'T': 9}
lg = lambda p: math.log(min(max(p, 1e-4), 1-1e-4)/(1-min(max(p, 1e-4), 1-1e-4))); sg = lambda v: 1/(1+math.exp(-v))


def implied(o):
    """American odds to the chance they ask for."""
    return -o/(100-o) if o < 0 else 100/(100+o)


def decimal(o): return 1+100/-o if o < 0 else 1+o/100


def american(p):
    """The fair price for a chance, rounded the way the apps show one."""
    if p <= 0 or p >= 1: return None
    return -round(100*p/(1-p)) if p > .5 else round(100*(1-p)/p)


def over(mu, k, c):
    """Chance of k or more when he averages mu. Spread learned from past games."""
    mu = max(mu, .05); r = 1/math.exp(min(max(c[0]+c[1]*math.log(mu), -8), 3)); q = mu/(r+mu); p = (1-q)**r; s = p
    for i in range(int(k)-1): p *= (i+r)/(i+1)*q; s += p
    return max(1-s, 1e-9) if k > 0 else 1.


def average_from(line, f, c):
    """The average that gives chance f of going over the sportsbook's line."""
    k = math.floor(line)+1; lo, hi = .03, 80.
    for _ in range(45):
        m = (lo+hi)/2
        if over(m, k, c) > f: hi = m
        else: lo = m
    return (lo+hi)/2


def book_average(stat, line, po, pu):
    """The average DraftKings' main line stands for, with its cut taken out."""
    a, b = implied(po), implied(pu); return average_from(line, a/(a+b), SET['spread'][stat])


def chances(stat, line, po, pu, mine=None):
    """His chance of 1 or more, 2 or more, ... from the sportsbook's main line with its cut out, plus a share of my own number."""
    c = SET['spread'][stat]; w = SET['fix'][stat]; mu = book_average(stat, line, po, pu); out = []
    for k in range(1, TOP[stat]+1):
        l = lg(over(mu, k, c)); m = (lg(over(mine, k, c))-l) if mine and w[4] else 0.; out.append(sg(w[0]+w[1]*l+w[2]*l*l+w[3]*abs(l)*l+w[4]*m))
    for i in range(1, len(out)): out[i] = min(out[i], out[i-1])   # 11 or more can't be likelier than 10 or more
    return out


def link(a, b):
    """How two picks from the same game move together. a and b: dict(kind P R A T W TD, who, team, game, pos)."""
    if a['game'] != b['game']: return 0.
    L = SET['links']
    if a['kind'] == 'TD' and b['kind'] == 'TD':
        if a['who'] == b['who']: return .999
        return L.get('td:'+('mate:'+''.join(sorted((a['pos'], b['pos']))) if a['team'] == b['team'] else 'opp'), 0.)
    if 'TD' in (a['kind'], b['kind']): return L['td:win'] if a['team'] == b['team'] else -L['td:win']
    if a['kind'] == 'W' and b['kind'] == 'W': return .999 if a['team'] == b['team'] else -.999
    rel = 'same' if a['who'] == b['who'] else 'mate' if a['team'] == b['team'] else 'opp'
    if rel == 'same' and a['kind'] == b['kind']: return .999
    return L.get(rel+':'+''.join(sorted(a['kind']+b['kind'])), 0.)


_Z = np.random.default_rng(11).standard_normal((40000, 14))


def all_hit(legs):
    """Chance every pick hits. Different games multiply. Picks from one game are counted together."""
    p = 1.; by = {}
    for x in legs: by.setdefault(x['game'], []).append(x)
    for g in by.values():
        if len(g) == 1: p *= g[0]['q']; continue
        n = len(g); C = np.array([[1. if i == j else link(g[i], g[j]) for j in range(n)] for i in range(n)]); w, v = np.linalg.eigh(C); C = (v*np.clip(w, 1e-3, None))@v.T; d = np.sqrt(np.diag(C)); C = C/d/d[:, None]
        p *= float((_Z[:, :n]@np.linalg.cholesky(C).T < np.array([ND.inv_cdf(min(max(x['q'], 1e-4), 1-1e-4)) for x in g])).all(1).mean())
    return p
