"""Who might sit before his team says so. For a team on the second night in a row that has not filed its injury report yet, the chance each regular sits, from his own record:
how often he sat on second nights and on other nights since Oct 2021, his minutes last night against his usual, what the last report said about him, how good he is, who is already out.

Tested Dec 30, 2026 on 10,771 cases since Oct 2023 it had never seen: it expected 1,139 absences and 1,203 came. Good players it put at 20% or more sat 29% of the time (629 cases),
the others 11%. The old rule, how good he is and nothing else, could not tell them apart. It did not make the win chances better, so it changes no forecast: it only names who to watch."""
import json, math, os, datetime as dt
from collections import defaultdict
import numpy as np
import league
K = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rest.json'))); BAR = .2


def chance(x):
    s, T = 0., K['trees']
    for i in T['root']:
        while T['f'][i] >= 0: i = T['l'][i] if x[T['f'][i]] <= T['t'][i] else T['r'][i]
        s += T['v'][i]
    return 1/(1+math.exp(-s))


def season(S, M):
    """Walks this season's finished games the way the test did. -> second nights, other nights, minutes by game, each team's last game"""
    two, one, mins, last = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), defaultdict(list), {}; tm, gs, n, lt, lg, cnt = defaultdict(float), defaultdict(float), defaultdict(int), {}, {}, defaultdict(int); by = {k: (d.a.values, d.mins.values, d.gs.values, d.coach.values) for k, d in S.box.groupby(['game_id', 'team'])}
    for a, v in K['through_april_2026'].items(): two[int(a)] = v[:2]; one[int(a)] = v[2:4]
    for a, v in K['minutes_last_ten'].items(): mins[int(a)] = [float(m) for m in v]
    val = lambda t: {a: cnt[t]-lg[a]-1 for a in n if lt.get(a) == t and n[a] >= 5 and tm[a]/n[a] >= M.REGULAR_MIN and cnt[t]-lg[a] <= 25}
    for _, d in S.past.groupby('date'):
        new = []
        for r in d.itertuples():
            for t in (r.home, r.away):
                b = by.get((r.game_id, t))
                if b is not None: new.append((t, r, b, val(t)))
        for t, r, b, V in new:
            there = {a for a, m, c in zip(b[0], b[1], b[3]) if m > 0 or c}; got = dict(zip(b[0], b[1])); gap = (r.date-last[t].date).days if t in last else 99
            for a, missed in V.items():
                if missed == 0: c = two if gap == 1 else one; c[a] = [c[a][0]+(a not in there), c[a][1]+1]
                if got.get(a, 0) > 0: mins[a].append(float(got[a]))
            for a, m, g, c in zip(*b):
                if m > 0: tm[a] += m; gs[a] += g; n[a] += 1; lt[a] = t; lg[a] = cnt[t]
            cnt[t] += 1; last[t] = r
    return two, one, mins, last, cnt


def before(work, R, names, r, t):
    """What the last report 15 minutes or more before that game said about each player of team t."""
    at = (R.tip_of(r)-dt.timedelta(minutes=15)).astimezone(R.ET); at = at.replace(minute=at.minute//15*15, second=0, microsecond=0)
    for k in range(6):
        s = (at-dt.timedelta(minutes=15*k)).strftime('%Y-%m-%d_%I_%M%p'); p = os.path.join(work, f'before_{s}.pdf')
        if os.path.exists(p) or league.fetch(league.REPORTS.format(s), p) is not None:
            _, got, _, _ = league.rows(league.text(p), R.team); d = at.strftime('%m/%d/%Y'); out = {}
            for day, q, who, st in got:
                if day == d and q == t and who: last, _, first = who.partition(','); out[names.find(t, first.strip(), last.strip())] = R.STATUS[st.upper()]
            return out
    return {}


def likely(B, rep, work, R, M):
    """{team: [(player id, chance)]} for each team not filed yet and playing a second night in a row, most likely first."""
    quiet = [t for t, v in rep.items() if v is None]
    if not quiet: return {}
    S, reg = B['S'], B['regulars']; two, one, mins, last, cnt = season(S, M); names = R.Names(S); day = dt.date.fromisoformat(B['day']); game = {t: r for r in B['games'].itertuples() for t in (r.home, r.away)}; out = {}
    for t in quiet:
        if t not in last or (day-last[t].date.date()).days != 1: continue
        said = before(work, R, names, last[t], t); V = reg.value[t]; gone = sum(max(v, 0) for a, v in V.items() if reg.missed[a] > 0); late = float(min(cnt[game[t].home], cnt[game[t].away]) >= 60); z = []
        for a, v in V.items():
            if reg.missed[a] != 0: continue
            m = mins[a]; b, o = two[a], one[a]; p2, p1 = (b[0]+1.2)/(b[1]+10), (o[0]+.4)/(o[1]+10); usual = float(np.mean(m[-10:])) if m else 0.; now = m[-1] if m else 0.; s = said.get(a, ''); back = K['through_april_2026'].get(str(a), [0]*5)[4]
            f = dict(v_=min(max(v, -3), 14), heavy=now-usual, mavg=usual, lo=math.log(p2/(1-p2)), own_n=b[1], l1=math.log(p1/(1-p1)), lsP=float(s in ('P', 'A')), lsQ=float(s in ('Q', 'D')), late=late, lb=math.log1p(back), outv=gone); z.append((a, chance([f[k] for k in K['names']]), v))
        out[t] = sorted(z, key=lambda q: -q[1])
    return out


def watch(B, rep, work, R, M, most=2):
    """For the sheet: up to two good players a team at 20% or more."""
    return {t: [dict(name=R.Names(B['S']).name[a], chance=round(100*p)) for a, p, v in sorted((q for q in z if q[1] >= BAR and q[2] >= 5), key=lambda q: -q[1]*q[2])[:most]] for t, z in likely(B, rep, work, R, M).items()}
