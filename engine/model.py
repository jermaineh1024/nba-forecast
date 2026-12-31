"""NBA morning forecast, one day at a time.

Two versions run side by side. "first" is the method sealed on Dec 29, 2026, unchanged. "mine" is the version tuned on Dec 30, 2026 (tuned.py, tuned_plan.json, trees.npz, luck.npz): better minutes, players with
little NBA time counted lower, part of the shooting luck taken out of the on-court ratings, teams with nothing left to play for, and team weights learned from every season through 2025-26.

Start = state.npz + tables.json (everything the method knew before this season) plus this season's public box scores and play-by-play.
Only games before the chosen day are used. The game number is the plan sealed on Dec 29, 2026 (plan.json), unchanged.
Player projections and the lineup update come from daily_plan.json, fitted on games before Jan 17, 2023."""
import json, os, re, time, unicodedata, urllib.request
from collections import defaultdict
from math import erf
import numpy as np, pandas as pd
import tuned

HERE = os.path.dirname(os.path.abspath(__file__)); SEASON = 2027
RAW = 'https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/'
FILES = {'schedule.parquet': f'schedules/parquet/nba_schedule_{SEASON}.parquet', 'box.parquet': f'player_box/parquet/player_box_{SEASON}.parquet', 'plays.parquet': f'pbp/parquet/play_by_play_{SEASON}.parquet'}
BOX = ['points', 'field_goals_made', 'field_goals_attempted', 'three_point_field_goals_made', 'three_point_field_goals_attempted', 'free_throws_made', 'free_throws_attempted', 'offensive_rebounds', 'defensive_rebounds', 'assists', 'steals', 'blocks', 'turnovers', 'fouls']
REPLACEMENT, PRIOR_MIN, PRIOR_RATE, REGULAR_MIN = 0.28, 100, 0.36, 15
Phi = lambda z: .5*(1+erf(z/2**.5))
key = lambda s: re.sub(r'[^a-z]', '', re.sub(r'\b(jr|sr|ii|iii|iv)\b', '', unicodedata.normalize('NFD', str(s)).encode('ascii', 'ignore').decode().lower()))
chance = lambda x, ab: 1/(1+np.exp(-(ab[0]+ab[1]*np.asarray(x, float))))


# ------------------------------------------------------------------ files
def download(folder):
    os.makedirs(folder, exist_ok=True); sizes = {}
    for name, path in FILES.items():
        for k in range(5):
            try:
                with urllib.request.urlopen(RAW+path, timeout=90) as r: b = r.read()
                if b[:4] != b'PAR1' or b[-4:] != b'PAR1': raise IOError('incomplete file')
                open(os.path.join(folder, name), 'wb').write(b); sizes[name] = len(b); break
            except Exception as e:
                if k == 4: raise SystemExit(f'DOWNLOAD FAILED {name}: {e}')
                time.sleep(4*(k+1))
    return sizes


def plans(): return json.load(open(os.path.join(HERE, 'plan.json'))), json.load(open(os.path.join(HERE, 'daily_plan.json')))


class State:
    def __init__(self):
        z = np.load(os.path.join(HERE, 'state.npz')); t = json.load(open(os.path.join(HERE, 'tables.json'))); self.t = t
        self.ids = z['ids'].astype(np.int64); n = len(self.ids); self.B, self.M, self.v = z['B'].astype(float), z['M'].astype(float), z['v'].astype(float); self.last = pd.Timestamp(t['last_day'])
        A = np.zeros((n, n)); A[np.triu_indices(n)] = z['A']; self.A = A+np.triu(A, 1).T; self.FB, self.FM = z['FB'].astype(float), z['FM'].astype(float)
        self.mids = z['mids'].astype(np.int64); self.op, self.on, self.dr, self.dn = (z[k].astype(float) for k in ('op', 'on', 'dr', 'dn')); self.mlast = pd.Timestamp(t['matchup_last_day'])
        self.pair = {(int(a), int(b)): (float(c), float(d)) for a, b, c, d in zip(self.mids[z['pi']], self.mids[z['pj']], z['pc'], z['pq'])}
        self.height = {int(k): v for k, v in t['heights'].items()}; self.weights = np.array(t['box_weights']); self.shot = t['shot_worth']; self.typical = t['typical_style']
        tup = lambda d: {tuple(k.split('|')): v for k, v in d.items()}; self.sit, self.sit_active, self.sit_absent = tup(t['sit_table']), tup(t['sit_active']), t['absent_sit']
        z = np.load(os.path.join(HERE, 'luck.npz')); self.v_luck, self.shooters, self.league = z['v'].astype(float), {int(a): r for a, r in zip(z['who'], z['record'].astype(float))}, z['league'].astype(float)
        self.edge = pd.DataFrame(t['edge_days'], columns=['date', 'sum', 'size']).assign(date=lambda d: pd.to_datetime(d.date)).set_index('date')


# ------------------------------------------------------------------ this season's games and boxes, cut off before the chosen day
class Season:
    def __init__(self, folder, day):
        day = pd.Timestamp(day); self.day = day; s = pd.read_parquet(os.path.join(folder, 'schedule.parquet')); s = s[(s.season_type == 2)]
        s = s[s.home_id.astype(int).between(1, 30) & s.away_id.astype(int).between(1, 30)].drop_duplicates('game_id'); s['d'] = pd.to_datetime(s.game_date)
        f = lambda s: pd.DataFrame(dict(game_id=s.game_id.astype('int64'), season=SEASON, date=s.d, home=s.home_id.astype(int), away=s.away_id.astype(int), home_name=s.home_abbreviation, away_name=s.away_abbreviation, home_team=s.home_name, away_team=s.away_name, neutral=s.neutral_site.fillna(False).astype(bool), tip=s.date, status=s.status_type_name))
        old = s[(s.status_type_completed == True) & (s.d < day)]; g = f(old); g['hs'], g['as_'] = old.home_score.astype(int), old.away_score.astype(int); g['m'] = g.hs-g.as_; self.past = g[g.m != 0].sort_values(['date', 'game_id']).reset_index(drop=True)
        t = f(s[(s.d == day) & ~s.status_type_name.isin(['STATUS_POSTPONED', 'STATUS_CANCELED'])]); self.today = t.sort_values('game_id').reset_index(drop=True)
        gone = s[(s.d < day) & (s.status_type_completed != True) & ~s.status_type_name.isin(['STATUS_POSTPONED', 'STATUS_CANCELED'])]; self.unfinished = [f'{a} at {h} {d.date()}' for a, h, d in zip(gone.away_abbreviation, gone.home_abbreviation, gone.d)]
        self.g = pd.concat([self.past, self.today.assign(hs=np.nan, as_=np.nan, m=np.nan)]).sort_values(['date', 'game_id']).reset_index(drop=True); keep = set(self.past.game_id)
        p = pd.read_parquet(os.path.join(folder, 'box.parquet')); p = p[(p.season_type == 2) & p.team_id.between(1, 30) & p.athlete_id.notna() & p.game_id.isin(keep)].drop_duplicates(['game_id', 'athlete_id']); b = p[BOX].fillna(0).astype(float); n = lambda c: p[c].fillna(0).astype(float)
        b['mins'] = n('minutes'); b['game_id'], b['a'], b['team'], b['name'] = p.game_id.astype('int64'), p.athlete_id.astype('int64'), p.team_id.astype(int), p.athlete_display_name; b['coach'] = (p.did_not_play == True) & p.reason.fillna('').str.upper().str.contains('COACH'); b['starter'] = p.starter == True; b['pos'] = p.athlete_position_abbreviation
        b['gs'] = n('points')+.4*n('field_goals_made')-.7*n('field_goals_attempted')-.4*(n('free_throws_attempted')-n('free_throws_made'))+.7*n('offensive_rebounds')+.3*n('defensive_rebounds')+n('steals')+.7*n('assists')+.7*n('blocks')-.4*n('fouls')-n('turnovers'); self.box = b.reset_index(drop=True)
        e = pd.read_parquet(os.path.join(folder, 'plays.parquet')); self.plays = e[(e.season_type == 2) & e.game_id.isin(keep) & e.home_team_id.between(1, 30) & e.away_team_id.between(1, 30)].sort_values(['game_id', 'period_number', 'order_index'], kind='stable'); self.no_box = sorted(keep-set(b.game_id)); self.no_plays = sorted(keep-set(self.plays.game_id))


def old_rating(g, H=2.3):
    """The first method's rating: half season margin, half last-20 margin adjusted for opponent and court, times 0.8, plus the home edge. Also the last meeting."""
    own, gp, prev = np.full(len(g), np.nan), np.zeros(len(g)), np.full(len(g), np.nan); T, met = {t: [] for t in range(1, 31)}, {}; wp = lambda t: np.mean([x[0] > 0 for x in T[t]]) if T[t] else .5
    def rate(t): a = T[t]; return .5*np.mean([x[0] for x in a])+.5*np.mean([x[0]+(wp(x[1])-.5)*28-x[2]*H for x in a[-20:]])
    for _, d in g.groupby('date'):
        for r in d.itertuples():
            n = min(len(T[r.home]), len(T[r.away])); gp[r.Index] = n
            if n >= 5: own[r.Index] = .8*(rate(r.home)-rate(r.away))+(0 if r.neutral else H)
            p = met.get(frozenset((r.home, r.away)))
            if p: prev[r.Index] = (1 if p[0] == r.home else -1)*p[1]
        for r in d.itertuples():
            if r.m != r.m: continue
            h = 0 if r.neutral else 1; T[r.home].append((r.m, r.away, h)); T[r.away].append((-r.m, r.home, -h)); met[frozenset((r.home, r.away))] = (r.home, r.m)
    return own, gp, prev


# ------------------------------------------------------------------ expected minutes
def walk(g, box):
    """One row per player per team game: usual minutes (recent games count more), what happened to him last game, how long he has been out. Also his share of starts and season scoring average."""
    rows = []; by = {k: list(zip(d.a.values, d.mins.values, d.coach.values, d.starter.values, d.points.values)) for k, d in box.groupby(['game_id', 'team'])}; P, team_of, count = {}, {}, {}; roster = {t: set() for t in range(1, 31)}
    for _, d in g.groupby('date'):
        for r in d.itertuples():
            for t in (r.home, r.away):
                for a in roster[t]:
                    p = P[a]
                    if p[1] <= 0 or p[5] > 30: continue
                    rows.append((r.game_id, t, a, p[0]/p[1], p[2], p[4], p[5], p[6]/p[2], p[7]/p[2], p[8]/p[2]))
        for r in d.itertuples():
            for t in (r.home, r.away):
                b = by.get((r.game_id, t), ()); listed = set()
                if not b: continue
                for a, m, c, st, pts in b:
                    listed.add(a)
                    if team_of.get(a) != t:
                        if a in team_of: roster[team_of[a]].discard(a)
                        team_of[a] = t; roster[t].add(a); P.setdefault(a, [0., 0., 0, -1, 0, 0, 0., 0, 0.]); P[a][5] = 0
                    p = P[a]
                    if m > 0: p[0] = p[0]*.85+m; p[1] = p[1]*.85+1; p[2] += 1; p[4] = 0; p[5] = 0; p[6] += m; p[7] += st; p[8] += pts
                    else: p[4] = 2 if c else 1; p[5] += 1
                for a in roster[t]:
                    if a not in listed: P[a][4] = 1; P[a][5] += 1
    return pd.DataFrame(rows, columns=['game_id', 'team', 'a', 'usual', 'gp', 'last', 'streak', 'mpg', 'starts', 'avg_pts'])


def bucket(x): return np.select([x['last'].values == 0, x['last'].values == 2, x.streak.values == 1, x.streak.values == 2, x.streak.values <= 5, x.streak.values <= 10], ['played', 'benched', 'out 1', 'out 2', 'out 3-5', 'out 6-10'], 'out 11+')
def size(x): return np.select([x.usual.values >= 24, x.usual.values >= 14], ['big', 'middle'], 'small')


def spread(x, plays):
    """Usual minutes times the chance he plays, then scaled so each team adds up to 240 (nobody above 38, or his usual plus 6)."""
    k = pd.factorize(x.game_id.values*100+x.team.values)[0]; n = k.max()+1; e = x.usual.values*plays; top = plays*np.minimum(38, x.usual.values+6)
    for _ in range(5):
        gap = 240-np.bincount(k, e, n); room = np.maximum(top-e, 0); R = np.bincount(k, room, n); e = e+np.where(gap[k] > 0, room*np.minimum(1, gap/np.maximum(R, 1e-9))[k], 0)
    return e*(240/np.maximum(np.bincount(k, e, n), 1e-9))[k]


# ------------------------------------------------------------------ who was on the floor, and team shooting, from play-by-play
def shooting_luck(S, st):
    """Every three and free throw this season: points scored above what that shooter usually makes, from his own record before that day (home side plus, visitors minus). Two columns in the order of S.plays."""
    e = S.plays; made = (e.scoring_play == True).values; dist = e.shot_distance.fillna(0).values; t = e.text.astype(str).str.contains('three point|3-pt', case=False, regex=True).values; tried = (e.points_attempted if 'points_attempted' in e else e.shot_value if 'shot_value' in e else pd.Series(0, index=e.index)).values == 3
    three = (e.is_field_goal == True).values & np.where(made, (e.score_value == 3).values, t | (dist >= 23.5) | tried); day = e.game_id.map(S.g.set_index('game_id').date).values; side = np.where(e.team_id.values == e.home_team_id.values, 1., -1.); out = np.zeros((len(e), 2))
    for k, (hit, K, worth) in enumerate(((three, 200., 3.), ((e.is_free_throw == True).values, 40., 1.))):
        i = np.flatnonzero(hit & e.athlete_id_1.notna().values); q = pd.DataFrame(dict(i=i, who=e.athlete_id_1.values[i].astype('int64'), day=day[i], made=made[i].astype(float))); d = q.groupby(['who', 'day']).made.agg(['sum', 'size']); w = d.groupby(level=0); before_day = pd.DataFrame(dict(m=w['sum'].cumsum()-d['sum'], a=w['size'].cumsum()-d['size'])); j = before_day.reindex(pd.MultiIndex.from_arrays([q.who, q.day]))
        old = np.array([st.shooters[a][2*k:2*k+2] if a in st.shooters else (0., 0.) for a in q.who]).reshape(-1, 2); p = (old[:, 0]+j.m.values+K*st.league[k])/(old[:, 1]+j.a.values+K); out[i, k] = (q.made.values-p)*worth*side[i]
    return out


def ten_man(S, luck=None):
    box, rows = S.box, []; roster = {k: dict(zip(d.a, d.team)) for k, d in box[box.mins > 0].groupby('game_id')}; first = {k: set(d.a) for k, d in box[box.starter & (box.mins > 0)].groupby(['game_id', 'team'])}
    L = np.zeros((len(S.plays), 2)) if luck is None else luck; pl = S.plays.assign(_i=np.arange(len(S.plays)))
    for gid, d in pl[pl.game_id.isin(box.game_id)].groupby('game_id', sort=False):
        who = roster.get(gid, {}); H = int(d.home_team_id.iloc[0]); teams = set(who.values())
        if len(teams) != 2 or H not in teams: continue
        A = next(t for t in teams if t != H); prev = {t: set(first.get((gid, t), ())) for t in teams}; last = 0
        for per, q in d.groupby('period_number', sort=True):
            Lq = 720 if per <= 4 else 300; T = q.start_quarter_seconds_remaining.fillna(0).clip(0, Lq).values; a1, a2 = q.athlete_id_1.values, q.athlete_id_2.values; ty = q.type_text.astype(str).values; hs, as_ = q.home_score.values, q.away_score.values; on, seen = {t: set() for t in teams}, set(); cum = np.vstack([np.zeros(2), np.cumsum(L[q._i.values], 0)])
            for i in range(len(q)):
                sub = ty[i] == 'Substitution'
                if 'echnical' in ty[i]: continue
                for j, a in enumerate((a1[i], a2[i])):
                    if a == a and a in who and a not in seen:
                        seen.add(a)
                        if not (sub and j == 0): on[who[a]].add(a)
            for t in teams:
                if per == 1 and len(prev[t]) == 5: on[t] = set(prev[t])
                for a in prev[t]:
                    if len(on[t]) >= 5: break
                    if a not in seen: on[t].add(a)
            s0, m0, c0 = Lq, last, cum[0]
            def close(now, margin, c):
                if s0 > now and len(on[H]) == 5 and len(on[A]) == 5: rows.append((gid, *sorted(on[H]), *sorted(on[A]), s0-now, margin-m0, float((c-c0).sum())))
            for i in range(len(q)):
                if ty[i] == 'Substitution' and a1[i] in who:
                    t = who[a1[i]]; close(T[i], last, cum[i])
                    if s0 > T[i]: s0, m0, c0 = T[i], last, cum[i]
                    on[t].discard(a2[i]); on[t].add(a1[i])
                last = hs[i]-as_[i]
            close(0, last, cum[-1])
            for t in teams: prev[t] = set(on[t])
    return pd.DataFrame(rows, columns=['game_id']+[f'h{k}' for k in range(5)]+[f'a{k}' for k in range(5)]+['secs', 'margin', 'luck'])


def team_games(S, value):
    e = S.plays; f = e[(e.is_field_goal == True) & e.team_id.between(1, 30)].copy(); d = f.shot_distance.fillna(0).clip(0, 40); made = f.scoring_play == True; t = f.text.astype(str).str.contains('three point|3-pt', case=False, regex=True)
    f['three'] = np.where(made, f.score_value == 3, t | (d >= 23.5) | ((f.points_attempted == 3) if 'points_attempted' in f else False)); f['pts'] = np.where(made, np.where(f.three, 3, 2), 0); f['d'] = d.round().astype(int)
    f['kind'] = np.where(f.shot_family.isin(['layup', 'dunk', 'tip']), 'rim', np.where(f.shot_family == 'hook', 'hook', 'jump')); f['zone'] = np.where(f.three, 'three', np.where(d <= 4, 'rim', np.where(d <= 13, 'short', 'mid'))); f['cell'] = np.where(f.three, 't'+(f.d.clip(22, 30)).astype(str), f.kind+(f.d.clip(0, 23)).astype(str))
    f['worth'] = f.cell.map(value).fillna(f.pts.mean()); f['team'] = f.team_id.astype(int); g = f.groupby(['game_id', 'team']); out = pd.DataFrame(dict(fga=g.size(), pts=g.pts.sum(), worth=g.worth.sum()))
    for z in ('rim', 'short', 'mid', 'three'): k = f[f.zone == z].groupby(['game_id', 'team']); out[z+'_n'] = k.size(); out[z+'_pts'] = k.pts.sum(); out[z+'_worth'] = k.worth.sum()
    for nm, col in (('fast', 'is_transition'), ('second', 'is_second_chance_play')): k = f[f[col] == True].groupby(['game_id', 'team']); out[nm+'_n'] = k.size(); out[nm+'_pts'] = k.pts.sum()
    ft = e[(e.is_free_throw == True) & e.team_id.between(1, 30)]; k = ft.groupby(['game_id', ft.team_id.astype(int)]); out['fta'] = k.size(); out['ftm'] = k.scoring_play.sum().astype(float)
    p = e[e.offense_team_id.between(1, 30) & e.possession_number.notna()]; out['poss'] = p.groupby(['game_id', p.offense_team_id.astype(int)]).possession_number.nunique()
    tv = e[(e.is_turnover == True) & e.team_id.between(1, 30)]; out['tov'] = tv.groupby(['game_id', tv.team_id.astype(int)]).size(); ob = e[(e.is_offensive_rebound == True) & e.team_id.between(1, 30)]; out['orb'] = ob.groupby(['game_id', ob.team_id.astype(int)]).size()
    a = p[p.is_ato == True]; out['ato_poss'] = a.groupby(['game_id', a.offense_team_id.astype(int)]).possession_number.nunique(); s = a[(a.scoring_play == True)]; out['ato_pts'] = s.groupby(['game_id', s.offense_team_id.astype(int)]).score_value.sum()
    q = e.groupby(['game_id', 'period_number']).agg(h=('home_score', 'last'), a=('away_score', 'last'), home=('home_team_id', 'first'), away=('away_team_id', 'first')).reset_index(); q['m'] = q.h-q.a; w = q.pivot(index='game_id', columns='period_number', values='m')
    half, end = w[2], w[4]; ot = (w[5] if 5 in w else pd.Series(np.nan, w.index)).notna(); hm = q.groupby('game_id')[['home', 'away']].first()
    out = out.fillna(0).reset_index(names=['game_id', 'team']); out['home'] = out.team == out.game_id.map(hm.home); s = np.where(out.home, 1, -1); out['half1'] = s*out.game_id.map(half); out['half2'] = s*(out.game_id.map(end)-out.game_id.map(half)); out['overtime'] = out.game_id.map(ot).astype(float); out['season'] = SEASON
    return out


# ------------------------------------------------------------------ player ratings, scoring rates and team scoring history
def share(x):
    x = x.astype(float).copy()
    for _ in range(4): x = np.minimum(40, x*240/max(x.sum(), 1e-9))
    return x*240/max(x.sum(), 1e-9)


def ratings(S, st, x, fl, luck_share=0.):
    """Carries last season's running totals forward through yesterday, then solves once for today. Returns {player: rating per 48}, scoring rates per minute, the same ratings with `luck_share` of the shooting luck taken out, and how thin each player's record is (1 = never played, near 0 = thousands of recent minutes)."""
    g, box = S.g, S.box; day_of = g.set_index('game_id').date; ids = {int(a): i for i, a in enumerate(st.ids)}
    for a in pd.unique(np.r_[box.a.values, x.a.values]): ids.setdefault(int(a), len(ids))
    N, n0, K = len(ids), len(st.ids), len(BOX); B, M, A, v, FB, FM = np.zeros((N, K)), np.zeros(N), np.zeros((N, N)), np.zeros(N), np.zeros((N, 3)), np.zeros(N); B[:n0], M[:n0], A[:n0, :n0], v[:n0], FB[:n0], FM[:n0] = st.B, st.M, st.A, st.v, st.FB, st.FM; v2 = np.zeros(N); v2[:n0] = st.v_luck
    bx = box[box.mins > 0].assign(date=box.game_id.map(day_of)); three = lambda b: np.column_stack([b[:, 0], b[:, 7]+b[:, 8], b[:, 9]]); bd = {k: (np.array([ids[a] for a in d.a]), d.mins.values, d[BOX].values) for k, d in bx.groupby('date')}
    cols = [f'h{k}' for k in range(5)]+[f'a{k}' for k in range(5)]; fl = fl.assign(date=fl.game_id.map(day_of)); codes = fl[cols].apply(lambda s: s.map(ids)); ok = (codes.notna().all(axis=1) & fl.date.notna()).values; fl = fl[ok].reset_index(drop=True); Pm = codes[ok].values.astype(np.int64); fd = fl.groupby('date').indices; sec, mar, lucky = fl.secs.values.astype(float), fl.margin.values.astype(float), fl.luck.values.astype(float); sg = np.r_[np.ones(5), -np.ones(5)]
    x = x.assign(date=x.game_id.map(day_of)); xi = x.a.map(ids).values; where = x.groupby('date').indices; rp = np.zeros((len(x), 3)); day0 = st.last; r = None
    for day in sorted(g.date.unique()):
        day = pd.Timestamp(day); k = (day-day0).days; f1, f2, f3 = .5**(k/200), .5**(k/400), .5**(k/30); B *= f1; M *= f1; A *= f2; v *= f2; v2 *= f2; FB *= f3; FM *= f3; day0 = day; act = np.where(M > 1)[0]; low = act[M[act] < 350]; fringe = B[low].sum(0)/max(M[low].sum(), 1)
        if day in where: j = where[day]; i = xi[j]; rp[j] = (FB[i]+200*((three(B[i])+100*three(fringe[None]))/(M[i][:, None]+100)))/(FM[i][:, None]+200)
        if day == S.day:
            R = np.zeros((N, K)); R[act] = (B[act]+800*fringe)/(M[act]+800)[:, None]*48; pri = np.zeros(N); pri[act] = R[act]@st.weights[1:]+st.weights[0]; on = act[np.diag(A)[act] > .02]; Q = A[np.ix_(on, on)]; r = np.zeros(N); r[on] = pri[on]+np.linalg.solve(Q+30*np.eye(len(on)), v[on]-Q@pri[on]); off = np.setdiff1d(act, on); r[off] = pri[off]; r2 = r.copy(); r2[on] = pri[on]+np.linalg.solve(Q+30*np.eye(len(on)), v2[on]-Q@pri[on]); thin = 800/(M+800); break
        if day in bd: i, m, b = bd[day]; np.add.at(M, i, m); np.add.at(B, i, b); np.add.at(FM, i, m); np.add.at(FB, i, three(b))
        if day in fd:
            j = fd[day]; w = sec[j]/2880; y = mar[j]-2.3*w; y2 = y-luck_share*lucky[j]; P = Pm[j]
            for c in range(10):
                np.add.at(v, P[:, c], sg[c]*y); np.add.at(v2, P[:, c], sg[c]*y2)
                for d in range(10): np.add.at(A, (P[:, c], P[:, d]), sg[c]*sg[d]*w)
    return {a: float(r[i]) for a, i in ids.items()}, rp, {a: float(r2[i]) for a, i in ids.items()}, {a: float(thin[i]) for a, i in ids.items()}


# ------------------------------------------------------------------ the six ideas
ARENA = {1: (33.76, -84.40, 0), 2: (42.37, -71.06, 0), 3: (29.95, -90.08, 1), 4: (41.88, -87.67, 1), 5: (41.50, -81.69, 0), 6: (32.79, -96.81, 1), 7: (39.75, -105.01, 2), 8: (42.34, -83.06, 0), 9: (37.77, -122.39, 3), 10: (29.75, -95.36, 1), 11: (39.76, -86.16, 0), 12: (34.04, -118.27, 3), 13: (34.04, -118.27, 3), 14: (25.78, -80.19, 0), 15: (43.05, -87.92, 1), 16: (44.98, -93.28, 1), 17: (40.68, -73.98, 0), 18: (40.75, -73.99, 0), 19: (28.54, -81.38, 0), 20: (39.90, -75.17, 0), 21: (33.45, -112.07, 2), 22: (45.53, -122.67, 3), 23: (38.58, -121.50, 3), 24: (29.43, -98.44, 1), 25: (35.46, -97.52, 1), 26: (40.77, -111.90, 2), 27: (38.90, -77.02, 0), 28: (43.64, -79.38, 0), 29: (35.14, -90.05, 1), 30: (35.23, -80.84, 0)}
def miles(a, b): p, q = np.radians(a[:2]), np.radians(b[:2]); h = np.sin((q[0]-p[0])/2)**2+np.cos(p[0])*np.cos(q[0])*np.sin((q[1]-p[1])/2)**2; return 3959*2*np.arcsin(np.sqrt(h))


def fatigue(g, box):
    top = box[box.mins > 0].groupby(['game_id', 'team']).mins.apply(lambda s: np.sort(s.values)[-5:].sum()).to_dict(); rows = {}; past = {t: [] for t in range(1, 31)}
    for r in g.itertuples():
        for t in (r.home, r.away):
            P = past[t]; here = ARENA[r.home]; d = [(r.date-x[0]).days for x in P[-8:]]; x = dict(b2b=0., three4=0., week=0., miles=0., zones=0., ot=0., load=0.)
            if P:
                x['b2b'] = float(d[-1] == 1); x['three4'] = float(sum(k <= 3 for k in d) >= 2); x['week'] = float(sum(k <= 6 for k in d)); fresh = d[-1] <= 3; x['miles'] = miles(P[-1][1], here)/1000 if fresh else 0.; x['zones'] = abs(P[-1][1][2]-here[2]) if fresh else 0.; x['ot'] = float(d[-1] == 1 and P[-1][2]); x['load'] = sum(v[3] for v, k in zip(P[-8:], d) if k <= 6)/100
            rows[r.game_id, t] = x
        for t in (r.home, r.away): past[t].append((r.date, ARENA[r.home], r.overtime == 1, top.get((r.game_id, t), 180.)))
    k = list(rows); return pd.DataFrame([dict(game_id=a, team=b, **rows[a, b]) for a, b in k])


def before(T, cols, prior=0., mean=None):
    T = T.sort_values(['season', 'team', 'date']); k = T.groupby(['season', 'team']); n = k.cumcount(); out = {}
    for c in cols: s = k[c].cumsum()-T[c]; m = mean[c] if mean is not None else 0.; out[c] = (s+prior*m)/(n+prior)
    return pd.DataFrame(out, index=T.index).assign(game_id=T.game_id, team=T.team)
def both_sides(T):
    c = [x for x in T.columns if x not in ('game_id', 'team', 'season', 'home', 'date', 'overtime')]; o = T[['game_id', 'team']+c].merge(T[['game_id', 'team']].rename(columns={'team': 'other'}), on='game_id'); o = o[o.team != o.other]
    return T.merge(o.drop(columns='team').rename(columns={'other': 'team', **{x: 'o_'+x for x in c}}), on=['game_id', 'team'])
def shot_luck(D):
    D = D.copy()
    for p in ('', 'o_'): D[p+'l3'] = D[p+'three_pts']-D[p+'three_worth']
    return before(D, ['l3', 'o_l3'], prior=5.), ['l3', 'o_l3']
def coaching(T, g):
    D = T.copy(); pp = (D.pts+D.ftm)/D.poss; D['ato'] = D.ato_pts-D.ato_poss*pp; D['second'] = D.half2-D.half1; r = g.set_index('game_id'); D['res'] = np.where(D.home, 1, -1)*(D.game_id.map(r.m)-D.game_id.map(r.own)); met = D.game_id.map(r.prev_margin).notna()
    D['rematch'] = np.where(met & D.res.notna(), D.res.fillna(0), 0.); D['rem_n'] = (met & D.res.notna()).astype(float); T2 = D.sort_values(['season', 'team', 'date']); k = T2.groupby(['season', 'team']); n = k.cumcount()
    return pd.DataFrame(dict(game_id=T2.game_id, team=T2.team, ato=(k.ato.cumsum()-T2.ato)/(n+15), second=(k.second.cumsum()-T2.second)/(n+15), rematch=(k.rematch.cumsum()-T2.rematch)/((k.rem_n.cumsum()-T2.rem_n)+12))), ['ato', 'second', 'rematch']
STYLE = ['rim_pts', 'short_mid', 'three_pts', 'fast_pts', 'second_pts', 'ftm', 'tov', 'orb']
def clash(T, g, typical):
    """Attacking what the other side gives up: offense of one times defense of the other for each kind of score, against the league average over the same earlier days."""
    D = T.copy(); D['short_mid'] = D.short_pts+D.mid_pts; D['o_short_mid'] = D.o_short_pts+D.o_mid_pts; c = [p+x for p in ('', 'o_') for x in STYLE]
    for x in c: D[x] = D[x]/D.poss*100
    ty = pd.Series(typical)[c]; F = before(D, c, prior=8., mean=ty); day = D.groupby(['season', 'date'])[c].sum(); n = D.groupby(['season', 'date']).size(); lg = (day.groupby(level=0).cumsum()-day+100*ty).div(n.groupby(level=0).cumsum()-n+100, axis=0); i = D.set_index(['game_id', 'team'])
    k = list(zip(i.season.reindex(list(zip(F.game_id, F.team))).values, i.date.reindex(list(zip(F.game_id, F.team))).values)); F[c] = F[c].values-lg.reindex(k).values; i = F.drop_duplicates(['game_id', 'team']).set_index(['game_id', 'team'])[c]; h, a = i.reindex(list(zip(g.game_id, g.home))).values, i.reindex(list(zip(g.game_id, g.away))).values; n = len(STYLE)
    return sum(np.nan_to_num(h[:, k]*a[:, n+k]-a[:, k]*h[:, n+k]) for k, s in enumerate(STYLE) if s not in ('tov', 'orb'))


def matchup_history(today, x, st, day, lg=.225):
    """How each scorer has done against tonight's likely defenders in 2017-18 to 2025-26, beyond what both usually do."""
    f = .5**((day-st.mlast).days/365); at = {int(a): i for i, a in enumerate(st.mids)}; get = lambda arr, ids: np.array([arr[at[a]]*f if a in at else 0. for a in ids]); mi = {k: (d.a.values, d.exp.values) for k, d in x[x.exp >= 6].groupby(['game_id', 'team'])}; out = []
    for r in today.itertuples():
        v = []
        for t, u in ((r.home, r.away), (r.away, r.home)):
            if (r.game_id, t) not in mi or (r.game_id, u) not in mi: v.append(0.); continue
            a, ma = mi[r.game_id, t]; d, md = mi[r.game_id, u]; k = ma >= 18; a, ma = a[k], ma[k]; ha, hd = np.array([st.height.get(int(q), 78.) for q in a]), np.array([st.height.get(int(q), 78.) for q in d])
            Sx = md[None]*np.exp(-(ha[:, None]-hd[None])**2/18.); Sx /= Sx.sum(1, keepdims=True); R = np.array([[st.pair.get((int(p), int(q)), (0., 0.)) for q in d] for p in a]).reshape(len(a), len(d), 2); tot = R[..., 1].sum(1, keepdims=True); lam = tot/(tot+80); W = (1-lam)*Sx+lam*np.where(tot > 0, R[..., 1]/np.maximum(tot, 1e-9), 0); poss = ma/48*98; v.append(float((poss[:, None]*W*(R[..., 0]/(R[..., 1]+150))).sum()))
        out.append(v[0]-v[1])
    return np.array(out)


EAST = {1, 2, 4, 5, 8, 11, 14, 15, 17, 18, 19, 20, 27, 28, 30}
def out_of_race(past, games=82, spots=10):
    """How far each team is from having anything to play for, 0 to 1: games behind the last play-in spot, set against the games it has left. Zero for everyone until about 45 games are left."""
    w, n = {t: 0 for t in range(1, 31)}, {t: 0 for t in range(1, 31)}
    for r in past.itertuples(): w[r.home] += r.m > 0; w[r.away] += r.m < 0; n[r.home] += 1; n[r.away] += 1
    out = {}
    for t in range(1, 31):
        c = sorted([u for u in range(1, 31) if (u in EAST) == (t in EAST)], key=lambda u: -(w[u]/max(n[u], 1))); q = c[spots-1]; back = ((w[q]-w[t])+((n[t]-w[t])-(n[q]-w[q])))/2; left = games-n[t]; out[t] = float(np.clip((back-1)/max(left, 1)*4, 0, 1)*np.clip((45-left)/25, 0, 1))
    return out


# ------------------------------------------------------------------ value of regulars who are out
class Regulars:
    """Season-to-date value of every regular, what each team usually has missing, and what last game implied for today."""
    def __init__(self, S, sit):
        M, G, N, lt, lg, cnt, lost, streak, self.name, self.listed = defaultdict(float), defaultdict(float), defaultdict(int), {}, {}, defaultdict(int), defaultdict(list), {}, {}, {}
        by = {k: d for k, d in S.box.groupby(['game_id', 'team'])}; val = lambda t, k: {a: max(0., (G[a]+PRIOR_MIN*PRIOR_RATE)/(M[a]+PRIOR_MIN)-REPLACEMENT)*M[a]/N[a] for a in N if lt.get(a) == t and N[a] >= 5 and M[a]/N[a] >= REGULAR_MIN and k-lg[a] <= 25}
        for _, d in S.past.groupby('date'):
            new = []
            for r in d.itertuples():
                for t in (r.home, r.away):
                    b = by.get((r.game_id, t))
                    if b is None: continue
                    out = set(b.a[(b.mins > 0) | b.coach]); new.append((t, b, sum(v for a, v in val(t, cnt[t]).items() if a not in out)))
            for t, b, real in new:
                lost[t].append(real); self.listed[t] = set(b.a)
                for a, n, mi, gs, c in zip(b.a, b.name, b.mins, b.gs, b.coach):
                    self.name[a] = n
                    if mi > 0: M[a] += mi; G[a] += gs; N[a] += 1; lt[a] = t; lg[a] = cnt[t]; streak[a] = 'p'
                    else: streak[a] = 'b' if c else 'o'
                cnt[t] += 1
        self.value = {t: val(t, cnt[t]) for t in range(1, 31)}; self.missed = {a: cnt[lt[a]]-lg[a]-1 for a in N}; h = lost; self.base = {t: .5*np.mean(h[t])+.5*np.mean(h[t][-20:]) if h[t] else 0. for t in range(1, 31)}
        code = lambda a: 'b' if streak.get(a) == 'b' else str(min(self.missed[a], 6)); self.guess = {t: sum(v*sit.get(code(a), .1) for a, v in self.value[t].items()) for t in range(1, 31)}
    def by_report(self, t, status):
        """status: {player: letter} for the listed ones, or None when the team has not reported yet."""
        P = dict(O=.98, D=.92, Q=.44, P=.07, A=.07); out = 0.
        for a, v in self.value[t].items():
            m = self.missed[a]; p = (P.get(status.get(a), .045) if status is not None else .104 if m == 0 else (.89 if m >= 5 else .67) if a in self.listed.get(t, ()) else (.83 if m >= 5 else .57)); out += v*p
        return out
    def by_actives(self, t, out_ids): return sum(v for a, v in self.value[t].items() if a in out_ids)


# ------------------------------------------------------------------ put it together
def build(folder, day, say=print):
    """Everything known before `day`: one row per game today, one row per player."""
    P, D = plans(); st = State(); S = Season(folder, day); day = S.day; g = S.g; t0 = time.time()
    if len(S.today) == 0: return dict(day=str(day.date()), games=None, S=S)
    g['own'], g['gp'], g['prev_margin'] = old_rating(g); x = walk(g, S.box); x['plays'] = 1-np.array([st.sit[k] for k in zip(bucket(x), size(x))]); x['exp'] = spread(x, x.plays.values); fl = ten_man(S, shooting_luck(S, st)); T = team_games(S, st.shot); g['overtime'] = g.game_id.map(T.drop_duplicates('game_id').set_index('game_id').overtime).fillna(0)
    Q = tuned.plan(); r, rp, r2, thin = ratings(S, st, x, fl, Q['luck_share']); x['rp'], x['rr'], x['ra'] = rp.T; x['rating'] = x.a.map(r); x['rating_tuned'], x['thin'] = x.a.map(r2), x.a.map(thin); x['worth_per48'] = Q['rating']['players']*x.rating_tuned+Q['rating']['thin']*x.thin; td = S.today.game_id; k = x.game_id.isin(td)
    z = pd.DataFrame(0., index=range(2*len(td)), columns=T.columns); z['game_id'] = np.repeat(S.today.game_id.values, 2); z['team'] = S.today[['home', 'away']].values.ravel(); z['home'] = [True, False]*len(td); z['season'] = SEASON; z['poss'] = 1.; T = pd.concat([T[T.game_id.isin(g.game_id)], z]); T['date'] = T.game_id.map(g.set_index('game_id').date); Tb = both_sides(T); Tb['home'] = Tb.home.astype(bool)
    def join(F, cols, tag):
        i = F.drop_duplicates(['game_id', 'team']).set_index(['game_id', 'team'])[cols]; h, a = i.reindex(list(zip(g.game_id, g.home))).values, i.reindex(list(zip(g.game_id, g.away))).values
        for n, c in enumerate(cols): g[tag+c] = h[:, n]-a[:, n]
    join(fatigue(g, S.box), ['b2b', 'three4', 'week', 'miles', 'zones', 'ot', 'load'], 'f_'); F, c = shot_luck(Tb); join(F, c, 'l_'); F, c = coaching(Tb, g); join(F, c, 'c_'); g['clash'] = clash(Tb, g, st.typical)
    # home edge over the last 170 game days, altitude
    d = g[~g.neutral & g.m.notna()].groupby('date').m.agg(['sum', 'size']).reindex(sorted(S.past.date.unique())).fillna(0); e = pd.concat([st.edge, d]).iloc[-170:]; edge = (e['sum'].sum()+400*2.3)/(e['size'].sum()+400)
    t = g[g.game_id.isin(td)].copy().reset_index(drop=True); xt = x[k].copy(); W = (xt.exp/48*xt.rating).groupby([xt.game_id, xt.team]).sum(); t['worth'] = [W.get((q, h), 0.)-W.get((q, a), 0.) for q, h, a in zip(t.game_id, t.home, t.away)]
    t['edge'] = np.where(t.neutral, 0, edge); t['H'] = np.where(t.neutral, 0, 2.3); t['altitude'] = np.where(~t.neutral & t.home.isin([7, 26]), 1., 0.); t['history'] = matchup_history(t, xt, st, day); reg = Regulars(S, st.sit_absent)
    t['vm_last'] = [-((reg.guess[h]-reg.base[h])-(reg.guess[a]-reg.base[a])) for h, a in zip(t.home, t.away)]
    # expected total: league, both teams this season, both teams' last ten, the players expected to play
    tot = g[g.m.notna()].assign(tot=lambda q: q.hs+q.as_); dd = tot.groupby('date').tot.agg(['sum', 'size']); lg30 = dd['sum'].iloc[-30:].sum()/dd['size'].iloc[-30:].sum(); lg = tot.tot.mean(); long = pd.concat([tot[['date', 'game_id', 'home', 'tot']].set_axis(['date', 'game_id', 'team', 'tot'], axis=1), tot[['date', 'game_id', 'away', 'tot']].set_axis(['date', 'game_id', 'team', 'tot'], axis=1)]).sort_values(['date', 'game_id']); tm = {q: v.tot.values for q, v in long.groupby('team')}
    f1 = lambda q: (np.mean(tm[q])-lg)*len(tm[q])/(len(tm[q])+6) if q in tm else 0.; f2 = lambda q: np.mean(tm[q][-10:])-lg30 if q in tm else 0.; x['ep'] = x.exp*x.rp; E = x.groupby('game_id').ep.sum(); Ed = pd.DataFrame(dict(date=g.game_id.map(g.set_index('game_id').date).values, E=E.reindex(g.game_id).values)); past = Ed[Ed.date < day].groupby('date').E.agg(['sum', 'size']).iloc[-30:]; elg = past['sum'].sum()/past['size'].sum(); w = D['total']
    t['total'] = [lg30+w[0]+w[1]*(f1(h)+f1(a))+w[2]*(f2(h)+f2(a))+w[3]*(E.get(q, elg)-elg) for q, h, a in zip(t.game_id, t.home, t.away)]
    b = P['rating']; t['base'] = t.edge+b['players']*t.worth+b['old_rating']*(t.own-t.H)+b['altitude']*t.altitude
    for n, v in P['ideas'].items():
        if n != 'injuries': t['part_'+n] = v['trust']*sum(q*t[c].fillna(0) for c, q in v['weights'].items()) if v['trust'] else 0.   # rotations earned no trust, so it is not computed
    t['before_report'] = t.base+sum(t['part_'+n] for n in P['ideas'] if n != 'injuries'); xt['name'] = xt.a.map(reg.name)
    T = tuned.Tuned(); xt['ok'] = 1-np.array([st.sit_active[k] for k in zip(bucket(xt), size(xt))]); xt['on_list'] = np.clip(xt.plays/np.maximum(xt.ok, 1e-9), 0, 1); z = x[['game_id', 'team', 'a', 'usual', 'gp', 'last', 'streak', 'mpg']]; z = tuned.prepare(S, g, z, SEASON, t.set_index('game_id').before_report.to_dict()).set_index(['game_id', 'team', 'a'])[['pos', 'starts_now', 'm1', 'm2', 'typ_same', 'b2b', 'xm']]; xt = xt.join(z, on=['game_id', 'team', 'a'])
    xt['tuned'], xt['sits'] = T.expected(xt, xt.on_list.values); W = (xt.tuned/48*xt.worth_per48).groupby([xt.game_id, xt.team]).sum(); t['worth_tuned'] = [W.get((q, h), 0.)-W.get((q, a), 0.) for q, h, a in zip(t.game_id, t.home, t.away)]; c = Q['rating']
    race = out_of_race(S.past); t['part_race'] = [c['out_of_race']*(race[h]-race[a]) for h, a in zip(t.home, t.away)]; t['base_tuned'] = t.edge+t.worth_tuned+c['old_rating']*(t.own-t.H)+c['altitude']*t.altitude; t['raw_tuned'] = t.base_tuned+t.part_race+t.before_report-t.base; say(f'built {len(t)} games in {time.time()-t0:.0f} s')
    return dict(day=str(day.date()), games=t, players=xt.drop(columns=['date'], errors='ignore').reset_index(drop=True), regulars=reg, S=S, through=str(S.past.date.max().date()), edge=float(edge))


def with_report(B, report):
    """report: {team: {player: letter}} (None for a team that has not reported). Adds the news term, the score and every player's line."""
    P, D = plans(); st = State(); t, x, reg = B['games'].copy(), B['players'].copy(), B['regulars']; v = P['ideas']['injuries']; h = np.array([reg.by_report(q, report.get(q, {})) for q in t.home]); a = np.array([reg.by_report(q, report.get(q, {})) for q in t.away]); bh, ba = np.array([reg.base[q] for q in t.home]), np.array([reg.base[q] for q in t.away])
    t['vm_report'] = -((h-bh)-(a-ba)); t['part_injuries'] = v['trust']*v['weights']['report_news']*(t.vm_report-t.vm_last); t['mine'] = t.before_report+t.part_injuries
    C = P['curves']; t['chance'], t['chance_before_report'], t['chance_old'] = chance(t.mine, C['full']), chance(t.before_report, C['full']), chance(t.own, C['old']); pl = D['plays_by_status']; act = 1-np.array([st.sit_active[k] for k in zip(bucket(x), size(x))]); status, play = [], []
    for tm, i, p0, p1 in zip(x.team, x.a, x.plays, act):
        rep = report.get(tm, {}); s = rep.get(i) if rep is not None else None; status.append(s or ('?' if rep is None else '')); play.append(pl[s]*(p1 if s in 'QPA' else 1) if s else (p0 if rep is None else p1))
    x['status'], x['will_play'] = status, play; t, x = finish(t, x, x.will_play.values, D)
    # the tuned version takes over as "mine"; the sealed one is kept as "first"
    Q = tuned.plan(); t['first'], t['first_chance'], t['first_before_report'], t['first_base'] = t.mine, t.chance, t.before_report, t.base; x['first_pts'], x['first_min'] = x.pts, x.if_plays; raw = t.raw_tuned+t.part_injuries; t['base'], t['before_report'], t['mine'] = t.base_tuned, t.raw_tuned, raw; t['chance'], t['chance_before_report'] = chance(raw, Q['curve']), chance(t.raw_tuned, Q['curve'])
    on = np.array([(p0 if report.get(tm, {}) is None else pl[s] if s else 1.) for tm, s, p0 in zip(x.team, [s if s in pl else '' for s in x.status], x.on_list)]); e, sit = tuned.Tuned().expected(x, on); x['will_play'] = on*(1-sit); return finish_tuned(t, x, e, Q)


def finish(t, x, plays, D, minutes=None):
    x = x.copy(); e = spread(x, plays); x['if_plays'] = np.where(plays > 0, e/np.maximum(plays, 1e-9), 0.); x['e'] = e
    if minutes is not None:
        w = D['minutes_with_starters']; q = x.starter-x.starts; m = np.clip(w[0]*x.if_plays+w[1]*q+w[2]*q*x.if_plays/24+w[3]*x.starter+w[4], 0, 42); m = np.where(plays > 0, m, 0.); e = m*plays; k = e/pd.Series(e, index=x.index).groupby([x.game_id, x.team]).transform('sum')*240; x['if_plays'] = np.where(plays > 0, k/np.maximum(plays, 1e-9), 0.); x['e'] = k
    t['home_pts'], t['away_pts'] = (t.total+t.mine)/2, (t.total-t.mine)/2; pts = {**{(q, h): v for q, h, v in zip(t.game_id, t.home, t.home_pts)}, **{(q, a): v for q, a, v in zip(t.game_id, t.away, t.away_pts)}}; k = np.array([pts[q] for q in zip(x.game_id, x.team)])/(x.e*x.rp).groupby([x.game_id, x.team]).transform('sum').values
    x['pts'] = x.if_plays*x.rp*k; x['reb'], x['ast'] = x.if_plays*x.rr, x.if_plays*x.ra; q = np.sqrt(np.maximum(x.pts, 0)); lo, hi = D['points_low'], D['points_high']; x['lo'], x['hi'] = np.ceil(np.maximum(0, x.pts+lo[0]*q+lo[1])), np.floor(x.pts+hi[0]*q+hi[1]); return t, x


def finish_tuned(t, x, e, Q):
    """Player lines from the tuned minutes. e: minutes counting the chance he plays (each team adds up to 240)."""
    x = x.copy(); x['e'] = e; x['if_plays'] = np.where(x.will_play > 0, np.minimum(e/np.maximum(x.will_play, 1e-9), 44), 0.); t['home_pts'], t['away_pts'] = (t.total+t.mine)/2, (t.total-t.mine)/2; pts = {**{(q, h): v for q, h, v in zip(t.game_id, t.home, t.home_pts)}, **{(q, a): v for q, a, v in zip(t.game_id, t.away, t.away_pts)}}; k = np.array([pts[q] for q in zip(x.game_id, x.team)])/(x.e*x.rp).groupby([x.game_id, x.team]).transform('sum').values
    x['pts'] = x.if_plays*x.rp*k; x['reb'], x['ast'] = x.if_plays*x.rr, x.if_plays*x.ra; q = np.sqrt(np.maximum(x.pts, 0)); lo, hi = Q['points_low'], Q['points_high']; x['lo'], x['hi'] = np.ceil(np.maximum(0, x.pts+lo[0]*q+lo[1])), np.floor(x.pts+hi[0]*q+hi[1]); return t, x


def with_lineups(t, x, reg, actives, starters, game_ids):
    """actives/starters: {team: set of player ids}. Uses the weights in daily_plan.json: how far the number should move once the active lists are known."""
    P, D = plans(); st = State(); t, x = t[t.game_id.isin(game_ids)].copy(), x[x.game_id.isin(game_ids)].copy(); on = np.array([i in actives[q] for i, q in zip(x.a, x.team)]); x['starter'] = np.array([float(i in starters[q]) for i, q in zip(x.a, x.team)]); act = 1-np.array([st.sit_active[k] for k in zip(bucket(x), size(x))]); plays = np.where(on, np.where(x.starter == 1, 1., act), 0.); known = spread(x, np.where(on, act, 0.)); W = pd.Series(known/48*x.rating.values, index=x.index).groupby([x.game_id, x.team]).sum()
    t['worth_known'] = [W.get((q, h), 0.)-W.get((q, a), 0.) for q, h, a in zip(t.game_id, t.home, t.away)]; out = {q: {a for a in reg.value[q] if a not in actives[q]} for q in set(t.home)|set(t.away)}; t['vm_known'] = [-((reg.by_actives(h, out[h])-reg.base[h])-(reg.by_actives(a, out[a])-reg.base[a])) for h, a in zip(t.home, t.away)]
    w = D['lineup_weights']; t['morning'] = t.mine; t['first'] = t.first_before_report+w[0]*(t.worth_known-t.worth)+w[1]*(t.vm_known-t.vm_last); t['first_chance'] = chance(t['first'], P['curves']['full']); x['will_play'] = plays; x['status'] = np.where(on, np.where(x.starter == 1, 'S', ''), 'O')
    T, Q = tuned.Tuned(), tuned.plan(); v = Q['lineup_weights']; e, _ = T.expected(x, on); W = pd.Series(e/48*x.worth_per48.values, index=x.index).groupby([x.game_id, x.team]).sum(); t['worth_known_tuned'] = [W.get((q, h), 0.)-W.get((q, a), 0.) for q, h, a in zip(t.game_id, t.home, t.away)]
    raw = t.raw_tuned+v[0]*(t.worth_known_tuned-t.worth_tuned)+v[1]*(t.vm_known-t.vm_last); t['mine'] = raw; t['chance'] = chance(raw, Q['curve']); e, sit = T.expected(x, on, x.starter.values); x['will_play'] = np.where(on, 1-sit, 0.); return finish_tuned(t, x, e, Q)
