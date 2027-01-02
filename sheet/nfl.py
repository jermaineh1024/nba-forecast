"""Touchdown chances for every NFL game in the next week, and who wins by DraftKings' own price.

python3 nfl.py make WORKDIR       writes WORKDIR/nfl.json
Reads play-by-play, snap counts and rosters from nflverse, injuries and lines from ESPN. The formula was learned on 2020 to 2026 and judged on seasons it hadn't seen (RESULTS8.txt)."""
import datetime as dt, json, os, subprocess, sys, time, warnings
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from odds_math import HERE, american, all_hit, implied
warnings.filterwarnings('ignore')

ET = ZoneInfo('America/New_York'); REL = 'https://github.com/nflverse/nflverse-data/releases/download'; ESPN = 'https://site.api.espn.com/apis/site/v2/sports/football/nfl'
FIX = {'WSH': 'WAS', 'LAR': 'LA'}; C = ['game_id', 'season', 'week', 'season_type', 'home_team', 'away_team', 'posteam', 'game_date', 'spread_line', 'total_line', 'rusher_player_id', 'receiver_player_id', 'td_player_id', 'rush_attempt', 'pass_attempt', 'qb_kneel', 'two_point_attempt', 'yardline_100', 'air_yards', 'touchdown', 'sack']
YB = [0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100]; POS = {'QB': 0, 'RB': 1, 'WR': 2, 'TE': 3}; STATS = ('car', 'xr', 'in5', 'tgt', 'xt', 'ez', 'offense_pct')


FAILS = [0]


def get(url, n=3):
    for k in range(n if FAILS[0] < 6 else 1):   # once a source is clearly down, stop waiting for it
        r = subprocess.run(['curl', '-s', '--max-time', '40', url], capture_output=True, text=True).stdout
        try: return json.loads(r)
        except ValueError:
            FAILS[0] += 1
            if FAILS[0] < 6: time.sleep(1+2*k)


def load(folder, seasons):
    os.makedirs(folder, exist_ok=True); now = max(seasons)
    for y in seasons:
        for kind, name in (('pbp', f'play_by_play_{y}'), ('snap_counts', f'snap_counts_{y}'), ('weekly_rosters', f'roster_weekly_{y}')):
            p = f'{folder}/{name}.parquet'
            if os.path.exists(p) and y != now: continue
            for k in range(3):
                subprocess.run(['curl', '-sfL', '--max-time', '300', '-o', p+'.new', f'{REL}/{kind}/{name}.parquet'])
                try: pd.read_parquet(p+'.new', columns=['season']); os.replace(p+'.new', p); break
                except Exception: time.sleep(2+3*k)
            if not os.path.exists(p): raise SystemExit(f'TRY AGAIN: {name} could not be read')
    p = folder+'/players.parquet'
    if not os.path.exists(p): subprocess.run(['curl', '-sfL', '--max-time', '120', '-o', p, f'{REL}/players/players.parquet'])


def table(folder, seasons, S=None):
    """One row per skill player and game: what he did. With S=None the value of a touch is counted here and returned."""
    P = pd.concat([pd.read_parquet(f'{folder}/play_by_play_{y}.parquet', columns=C) for y in seasons], ignore_index=True); P = P[P.two_point_attempt != 1]
    ru = P[(P.rush_attempt == 1) & P.rusher_player_id.notna() & (P.qb_kneel != 1)].copy(); ta = P[(P.pass_attempt == 1) & P.receiver_player_id.notna() & (P.sack != 1)].copy()
    ru['b'] = pd.cut(ru.yardline_100, YB, labels=False); ta['b'] = pd.cut(ta.yardline_100, YB, labels=False); ta['ez'] = (ta.air_yards.fillna(0) >= ta.yardline_100).astype(int)
    if S is None:
        r, t = ru[ru.season <= 2023], ta[ta.season <= 2023]; r = ((r.touchdown == 1) & (r.td_player_id == r.rusher_player_id)).groupby(r.b).mean(); w = ((t.touchdown == 1) & (t.td_player_id == t.receiver_player_id)).groupby([t.b, t.ez]).agg(['sum', 'size']); w = (w['sum']+1)/(w['size']+20)
        S = dict(carry=[float(r.get(i, 0)) for i in range(11)], target=[[float(w.get((i, e), 0)) for e in (0, 1)] for i in range(11)])
    ru['x'] = ru.b.map(dict(enumerate(S['carry']))); ta['x'] = [S['target'][int(b)][e] if b == b else 0. for b, e in zip(ta.b, ta.ez)]
    a = ru.groupby(['game_id', 'posteam', 'rusher_player_id']).agg(car=('x', 'size'), xr=('x', 'sum'), in5=('yardline_100', lambda s: (s <= 5).sum())).reset_index().rename(columns={'rusher_player_id': 'id', 'posteam': 'team'}); b = ta.groupby(['game_id', 'posteam', 'receiver_player_id']).agg(tgt=('x', 'size'), xt=('x', 'sum'), ez=('ez', 'sum')).reset_index().rename(columns={'receiver_player_id': 'id', 'posteam': 'team'})
    ro = pd.concat([pd.read_parquet(f'{folder}/roster_weekly_{y}.parquet', columns=['season', 'week', 'team', 'gsis_id', 'espn_id', 'pfr_id', 'position', 'full_name', 'status']) for y in seasons]); q = pd.read_parquet(folder+'/players.parquet', columns=['gsis_id', 'pfr_id', 'espn_id', 'display_name', 'position'])
    pm = pd.concat([ro, q]).dropna(subset=['pfr_id', 'gsis_id']).drop_duplicates('pfr_id').set_index('pfr_id').gsis_id
    s = pd.concat([pd.read_parquet(f'{folder}/snap_counts_{y}.parquet') for y in seasons]); s = s[(s.offense_snaps > 0) & s.position.isin(['QB', 'RB', 'FB', 'WR', 'TE', 'HB'])].copy(); s['id'] = s.pfr_player_id.map(pm); s = s.dropna(subset=['id'])[['game_id', 'team', 'id', 'position', 'offense_pct']]
    D = s.merge(a.merge(b, on=['game_id', 'team', 'id'], how='outer'), on=['game_id', 'team', 'id'], how='outer')
    td = P[(P.touchdown == 1) & P.td_player_id.notna()].groupby(['game_id', 'td_player_id']).size().rename('td').reset_index().rename(columns={'td_player_id': 'id'}); D = D.merge(td, on=['game_id', 'id'], how='left')
    for c in STATS+('td',): D[c] = D[c].fillna(0)
    pos = q.dropna(subset=['gsis_id']).drop_duplicates('gsis_id').set_index('gsis_id').position; D['position'] = D.position.fillna(D.id.map(pos)).replace({'HB': 'RB', 'FB': 'RB'}); D = D[D.position.isin(list(POS))]
    gm = P.groupby('game_id').agg(season=('season', 'first'), week=('week', 'first'), date=('game_date', 'first'), home=('home_team', 'first'), away=('away_team', 'first'), sp=('spread_line', 'first'), tot=('total_line', 'first')).reset_index()
    return D.merge(gm, on='game_id'), ro, q, S


def features(D, mean):
    """What was known before each game. Rows for games still to come carry zeros for what happened."""
    D = D.sort_values(['date', 'game_id', 'team', 'id']).reset_index(drop=True); D['imp'] = np.where(D.team == D.home, (D.tot+D.sp)/2, (D.tot-D.sp)/2); D['opp'] = np.where(D.team == D.home, D.away, D.home); D['x'] = D.xr+D.xt
    t = D.groupby(['game_id', 'team'])[['x', 'xr', 'xt', 'car', 'tgt']].transform('sum')
    for c in ('x', 'xr', 'xt', 'car', 'tgt'): D['s_'+c] = D[c]/t[c].clip(lower=1e-6 if c[0] == 'x' else 1)
    X = pd.DataFrame(index=D.index)
    for c, h in (('s_x', 4), ('s_x', 12), ('s_car', 3), ('s_tgt', 4), ('s_xr', 6), ('s_xt', 6), ('offense_pct', 2), ('offense_pct', 8), ('td', 16), ('x', 8), ('in5', 8), ('ez', 8)):
        f, M, n, w = .5**(1/h), {}, np.zeros(len(D)), np.zeros(len(D))
        for i, (p, s, v, fut) in enumerate(zip(D.id.values, D.season.values, D[c].values, D.future.values)):
            a = M.get(p, [0., 0., s])
            if a[2] != s: a = [a[0]*.5, a[1]*.5, s]
            n[i], w[i] = a[0], a[1]; M[p] = a if fut else [a[0]*f+v, a[1]*f+1, s]
        X[f'{c}_{h}'] = (n+2*.6*D.position.map(mean[c]).values)/(w+2)
    D['sx'], D['sc'], D['stt'] = X['s_x_4'], X['s_car_3'], X['s_tgt_4']
    g = D[['game_id', 'team', 'date']].drop_duplicates().sort_values(['team', 'date']); g['n'] = g.groupby('team').cumcount(); D = D.merge(g[['game_id', 'team', 'n']], on=['game_id', 'team']); byt = {k: z for k, z in D.groupby(['team', 'n'])}; miss = {}
    for (tm, n), z in byt.items():
        have, seen = set(z.id), {}
        for j in (n-1, n-2, n-3):
            y = byt.get((tm, j))
            if y is None or y.season.iloc[0] != z.season.iloc[0]: continue
            for i, p, a, b, c in zip(y.id, y.position, y.sx, y.sc, y.stt): seen.setdefault(i, (p, a, b, c))
        o = [v for i, v in seen.items() if i not in have]; miss[z.game_id.iloc[0], tm] = (sum(v[1] for v in o if v[0] == 'RB'), sum(v[1] for v in o if v[0] in ('WR', 'TE')), sum(v[2] for v in o if v[0] == 'RB'), sum(v[3] for v in o if v[0] in ('WR', 'TE')))
    M = np.array([miss[a, b] for a, b in zip(D.game_id, D.team)]); k = D.groupby(['game_id', 'team']).sx; rel = D.sx/k.transform('sum'); relp = D.sx/D.groupby(['game_id', 'team', 'position']).sx.transform('sum'); rk = k.rank(ascending=False)
    dd = D.groupby(['game_id', 'opp', 'date', 'position', 'season']).x.sum().reset_index().sort_values('date'); dd['r'] = dd.x/dd.position.map(mean['allowed']); dd['d'] = dd.groupby(['opp', 'position']).r.transform(lambda s: s.shift().ewm(halflife=6, min_periods=3).mean()); allow = D.merge(dd[['game_id', 'opp', 'position', 'd']], on=['game_id', 'opp', 'position'], how='left').d.fillna(1).values
    L = lambda v, e=.02: np.log(np.maximum(v, 0)+e); pos = D.position.map(POS).values
    F = pd.DataFrame(dict(imp=np.log(D.imp), sx4=L(X.s_x_4), sx12=L(X.s_x_12), car=L(X.s_car_3), tgt=L(X.s_tgt_4), xr=L(X.s_xr_6), xt=L(X.s_xt_6), op2=L(X.offense_pct_2, .05), op8=L(X.offense_pct_8, .05), td=L(X.td_16, .05), x8=L(X.x_8, .03), in5=L(X.in5_8, .05), ez=L(X.ez_8, .05), rel=L(rel), relp=L(relp, .05), rk=np.log(rk), allow=L(allow, .1)))
    for p, i in POS.items():
        k = (pos == i).astype(float); F['p'+p] = k
        for c in ('sx4', 'td', 'op2', 'rel'): F[p+c] = F[c]*k
    F['orb'] = M[:, 0]*(pos == 1); F['orbc'] = M[:, 2]*(pos == 1); F['owr'] = M[:, 1]*(pos >= 2); F['owt'] = M[:, 3]*(pos >= 2); F['orbw'] = M[:, 0]*(pos != 1); F['td2'] = F.td**2; F['sx42'] = F.sx4**2; F['x82'] = F.x8**2
    return D, F


def coming(days=7):
    """Games in the next week, with DraftKings' lines as ESPN shows them."""
    now = dt.datetime.now(dt.timezone.utc); out = []
    for i in range(days):
        d = get(f'{ESPN}/scoreboard?dates={(now.astimezone(ET)+dt.timedelta(days=i)):%Y%m%d}')
        if d is None: raise SystemExit('TRY AGAIN: the NFL schedule could not be read')
        for e in d.get('events', []):
            c = e['competitions'][0]; t = {x['homeAway']: x['team'] for x in c['competitors']}; tip = dt.datetime.fromisoformat(e['date'].replace('Z', '+00:00'))
            if e['status']['type']['state'] != 'pre' or tip <= now or 'TBD' in (t['home']['abbreviation'], t['away']['abbreviation']): continue
            o = get(f"https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{e['id']}/competitions/{e['id']}/odds/100?lang=en&region=us") or {}; h, a = ((o.get(k) or {}).get('moneyLine') for k in ('homeTeamOdds', 'awayTeamOdds'))
            out.append(dict(id=f"{t['away']['abbreviation']}-{t['home']['abbreviation']}", ev=int(e['id']), away=t['away']['abbreviation'], home=t['home']['abbreviation'], away_name=t['away'].get('name') or t['away']['displayName'], home_name=t['home'].get('name') or t['home']['displayName'], tip=e['date'], day=f'{tip.astimezone(ET):%Y-%m-%d}', time=f'{tip.astimezone(ET):%-I:%M %p}', week=(e.get('week') or {}).get('number'), ty=(e.get('season') or {}).get('type'), spread=o.get('spread'), total=o.get('overUnder'), ml_h=h, ml_a=a))
    return out


def listed(ev):
    """Players DraftKings is taking touchdown bets on. ESPN shows the names without the prices."""
    d = get(f'https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{ev}/competitions/{ev}/odds/100/propBets?limit=1000') or {}; n = d.get('pageCount', 1); it = d.get('items', [])
    for p in range(2, n+1): it += (get(f'https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{ev}/competitions/{ev}/odds/100/propBets?limit=1000&page={p}') or {}).get('items', [])
    return {int(i['athlete']['$ref'].split('/')[-1].split('?')[0]) for i in it if (i.get('type') or {}).get('name') == 'Anytime Touchdown Scorer' and 'athlete' in i}


def parlays(games, players):
    """For each day: the likeliest two, three and four scorers, one a game. With a single game, the likeliest from that game."""
    out = []; G = {g['id']: g for g in games}
    for day in sorted({g['day'] for g in games}):
        ok = sorted((p for p in players if G[p['g']]['day'] == day and not p.get('s')), key=lambda p: -p['q']); n_g = len({p['g'] for p in ok}); sets = []
        for n in (2, 3, 4):
            c, seen = [], {}
            for p in ok:
                key = p['g'] if n_g >= n else (p['g'], p['t'])
                if seen.get(key, 0) >= (1 if n_g >= n else max(1, -(-n//(2*n_g)))): continue
                c.append(p); seen[key] = seen.get(key, 0)+1
                if len(c) == n: break
            if len(c) < n: continue
            legs = [dict(kind='TD', who=p['a'], team=p['t'], game=p['g'], pos=p['pos'], k=1, q=p['q']/1000, name=p['n']) for p in c]; q = all_hit(legs)
            if q >= .01: sets.append(dict(name={2: 'Two scorers', 3: 'Three scorers', 4: 'Four scorers'}[n], legs=legs, q=round(100*q, 2), fair=american(q), dk=None, starts=min(G[x['game']]['tip'] for x in legs)))
        if sets: out.append(dict(day=day, sets=sets))
    return out


def make(work):
    S = json.load(open(os.path.join(HERE, 'nfl_settings.json'))); games = coming(); now = dt.datetime.now(ET)
    if not games: return dict(games=[], players=[], parlays=[], made_text=f'{now:%-I:%M %p}', made_day=f'{now:%Y-%m-%d}')
    if sum(g['spread'] is None or g['total'] is None for g in games) > len(games)/2: raise SystemExit("TRY AGAIN: DraftKings' football lines could not be read")
    season = now.year if now.month >= 6 else now.year-1; folder = work+'/nfl'; Y = [season-2, season-1, season]; load(folder, Y); D, ro, q, _ = table(folder, Y, S); D['future'] = False
    last = ro[ro.season == season]; wk = last.week.max(); cur = last.sort_values('week').drop_duplicates('gsis_id', keep='last'); cur = cur[cur.week >= wk-1]; espn = pd.concat([cur, q.rename(columns={'display_name': 'full_name'})]).assign(e=lambda z: pd.to_numeric(z.espn_id, errors='coerce')).dropna(subset=['e', 'gsis_id']).drop_duplicates('e').set_index('e').gsis_id.to_dict(); name = pd.concat([cur.set_index('gsis_id').full_name, q.dropna(subset=['gsis_id']).drop_duplicates('gsis_id').set_index('gsis_id').display_name]); name = name[~name.index.duplicated()].to_dict(); on = dict(zip(cur.gsis_id, zip(cur.team, cur.status, cur.position)))
    inj = get(ESPN+'/injuries'); st = {}
    if inj is None: raise SystemExit('TRY AGAIN: the NFL injury list could not be read')
    for t in inj.get('injuries', []):
        for i in t.get('injuries', []):
            a = next((l['href'].split('/id/')[1].split('/')[0] for l in (i.get('athlete') or {}).get('links', []) if '/id/' in l.get('href', '')), None)
            if a and a.isdigit(): st.setdefault(espn.get(float(a)), i['status'])
    gone = {k for k, v in st.items() if v in ('Out', 'Doubtful', 'Injured Reserve', 'Suspension', 'Physically Unable to Perform')}; rows, lst = [], {}
    teams = set(D.team); games = [g for g in games if FIX.get(g['home'], g['home']) in teams and FIX.get(g['away'], g['away']) in teams]   # no all-star games
    if not games: return dict(games=[], players=[], parlays=[], made_text=f'{now:%-I:%M %p}', made_day=f'{now:%Y-%m-%d}')
    for g in games:
        h, a = FIX.get(g['home'], g['home']), FIX.get(g['away'], g['away']); dk = {espn.get(float(x)) for x in listed(g['ev'])}-{None}; lst[g['id']] = dk; sp, tot = g['spread'], g['total']
        if sp is None or tot is None: sp, tot = 0., 44.
        for tm in (h, a):
            past = D[D.team == tm].sort_values('date'); ids = set(past[past.game_id.isin(past.game_id.drop_duplicates().tail(3))].id) | {x for x in dk if on.get(x, ('',))[0] == tm}
            for x in ids:
                t = on.get(x)
                if x in gone or not t or t[0] != tm or t[1] not in ('ACT', 'INA'): continue
                ps = past[past.id == x].position.iloc[-1] if (past.id == x).any() else {'HB': 'RB', 'FB': 'RB'}.get(t[2], t[2])
                if ps in POS: rows.append(dict(game_id='next_'+g['id'], team=tm, id=x, position=ps, td=0., season=season, week=99, date=g['day'], home=h, away=a, sp=-float(sp), tot=float(tot), future=True, **{c: 0. for c in STATS}))
    D, F = features(pd.concat([D, pd.DataFrame(rows)], ignore_index=True), S['mean']); k = D.future.values; z = (F[k][S['cols']].values-np.array(S['center']))/np.array(S['scale']); D = D[k].assign(q=1/(1+np.exp(-(z@np.array(S['coef'])+S['intercept'])))); back = {v: k_ for k_, v in FIX.items()}; players = []
    for r in D.sort_values('q', ascending=False).itertuples():
        gid = r.game_id[5:]
        if r.q < .05 or (len(lst[gid]) >= 10 and r.id not in lst[gid]): continue
        p = dict(a=r.id, n=name.get(r.id, r.id), t=back.get(r.team, r.team), g=gid, pos=r.position, q=round(1000*r.q))
        if st.get(r.id) == 'Questionable': p['s'] = 'Q'
        players.append(p)
    for g in games:
        g['win'] = None
        if g['ml_h'] and g['ml_a']: x, y = implied(g['ml_h']), implied(g['ml_a']); g['win'] = round(1000*x/(x+y))
        g['listed'] = len(lst[g['id']])
    return dict(games=games, players=players, parlays=parlays(games, players), made_text=f'{now:%-I:%M %p}', made_day=f'{now:%Y-%m-%d}')


if __name__ == '__main__':
    N = make(sys.argv[2]); json.dump(N, open(sys.argv[2]+'/nfl.json', 'w'), ensure_ascii=False, separators=(',', ':')); print(f"NFL: {len(N['games'])} games, {len(N['players'])} players, {os.path.getsize(sys.argv[2]+'/nfl.json')//1024} KB")
    for d in N['parlays']:
        for s in d['sets']: print(' ', d['day'], s['name'], f"{s['q']}% fair {s['fair']:+d}:", ', '.join(f"{x['name']} {100*x['q']:.0f}%" for x in s['legs']))
