"""Turns today's sheet into picks: a chance for every player number both apps sell, three ready-made parlays, every game's score, this week's touchdown chances, and how yesterday's came out.

python3 picks.py score WORKDIR OUTDIR SAID_FILE [DONE_FILE] [--picks FILE] [--sheets FILE]                 scores every day that's over
python3 picks.py make WORKDIR [--prior FILE] [--done FILE] [--results FILE] [--out OUTDIR] [--website URL]   after sheet.py, trial.py and nfl.py have run
FILE is what db_list saved: picks (--prior and --picks), sheets, picks_said, picks_results (DONE_FILE and --done), and the record's results. --website is the other page's own picks file: when it's newer, today's parlays start from it, so both pages show the same ones.
It reads DraftKings' player prices from ESPN, does the math in odds_math.py and prints what to save. It never places a bet."""
import datetime as dt, glob, json, os, re, subprocess, sys, time, unicodedata
from zoneinfo import ZoneInfo
from odds_math import *

ET = ZoneInfo('America/New_York'); KIND = {'1': 'P', '3': 'R', '2': 'A', '4': 'T', '218': 'mP', '220': 'mR', '219': 'mA', '221': 'mT'}; WORD = dict(P='points', R='rebounds', A='assists', T='threes')
AIMS = (('Safer', .60, 3), ('Middle', .35, 4), ('Long shot', .12, 6))   # name, the all-hit chance to aim for, most picks
AVERAGED = '2027-01-01'   # from this day the winner number on show is mine and DraftKings' averaged
when = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00')); text = lambda x: 'to win' if x['kind'] == 'W' else 'to score a touchdown' if x['kind'] == 'TD' else f"{x['k']}+ {WORD[x['kind']]}"
whole = lambda v: math.floor(v+.5)   # rounds the way the page does
plain = lambda s: re.sub('[^a-z]', '', unicodedata.normalize('NFD', s).encode('ascii', 'ignore').decode().lower())


FAILS = [0]


def get(url, n=3):
    for k in range(n if FAILS[0] < 6 else 1):   # once a source is clearly down, stop waiting for it
        r = subprocess.run(['curl', '-s', '--max-time', '40', url], capture_output=True, text=True).stdout
        try: return json.loads(r)
        except ValueError:
            FAILS[0] += 1
            if FAILS[0] < 6: time.sleep(1+2*k)


def saved(path):
    out = {}
    for q in (open(path, encoding='utf-8') if path and os.path.exists(path) else []):
        try: d = json.loads(q)
        except ValueError: continue
        if isinstance(d, dict) and 'id' in d and isinstance(d.get('data'), dict): out[d['id'].split('/')[-1]] = d['data']
    return out


def num(x):
    try: return float(str(x).replace('+', '').replace('EVEN', '100'))
    except (TypeError, ValueError): return None


def props(ev):
    """DraftKings' main player lines and its "X or more" prices for one game."""
    main, more, pg = {}, {}, 1
    while True:
        d = get(f'https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{ev}/competitions/{ev}/odds/100/propBets?limit=1000&page={pg}')
        if d is None: return None
        for i in d.get('items', []):
            t, o = KIND.get(str((i.get('type') or {}).get('id'))), i.get('odds') or {}; pr = num((o.get('american') or {}).get('value'))
            if not t or pr is None or abs(pr) < 100 or 'athlete' not in i: continue
            a = int(i['athlete']['$ref'].split('/')[-1].split('?')[0])
            if t[0] == 'm': more[a, t[1], int(float(((i.get('current') or {}).get('target') or {}).get('value') or 0))] = pr
            else: main.setdefault((a, t), []).append((num((o.get('total') or {}).get('value')), pr))
        if pg >= d.get('pageCount', 1): break
        pg += 1
    out = {}
    for (a, t), m in main.items():
        m = [x for x in m if x[0] is not None][:2]
        if len(m) < 2 or m[0][0] != m[1][0] or not 1 < implied(m[0][1])+implied(m[1][1]) < 1.25: continue
        line, po, pu = m[0][0], m[0][1], m[1][1]; k = more.get((a, t, math.floor(line)+1))
        if k is not None and abs(implied(k)-implied(pu)) < abs(implied(k)-implied(po)): po, pu = pu, po   # the "or more" price says which side is the over
        out[a, t] = (line, po, pu)
    return out, more


def ready(legs, games, prior, status):
    """Three parlays from different games: picks near the chance each size needs, the best price for its chance first. Nobody appears twice.
    A team that hasn't filed its injury report yet is left out while two other games are open. A set from earlier today keeps every pick that still stands."""
    used, out, now = set(), [], dt.datetime.now(dt.timezone.utc); filed = [x for x in legs if not x.get('unfiled')]; pool = filed if len({x['game'] for x in filed}) >= 2 else legs
    byk = {(x['kind'], x['who'], x['k']): x for x in legs}; old = {s['name']: s for s in prior if when(s['starts']) > now}; keep = {}
    for nm, s in old.items():
        k = []
        for x in s['legs']:
            y = byk.get((x['kind'], x['who'], x['k']))
            if y and abs(y['q']-x['q']) <= .08: k.append(y); used.add(x['who'])
        keep[nm] = k
    for nm, aim, most in AIMS:
        n = min(len({x['game'] for x in pool}), most); c = list(keep.get(nm, []))
        if nm in old: n = min(max(len(old[nm]['legs']), 2), len({x['game'] for x in legs}))
        if n < 2: break
        t = aim**(1/n); seen = {x['game'] for x in c}
        for x in sorted((x for x in pool if abs(x['q']-t) <= .06 and x['who'] not in used), key=lambda x: -x['q']*decimal(x['dk'])):
            if len(c) >= n: break
            if x['game'] in seen: continue
            c.append(x); seen.add(x['game'])
        if len(c) < 2: continue
        used |= {x['who'] for x in c}; c.sort(key=lambda x: -x['q']); q = all_hit(c); d = math.prod(decimal(x['dk']) for x in c); s = dict(name=nm, legs=[{k: v for k, v in x.items() if k != 'unfiled'} for x in c], q=round(100*q, 2), fair=american(q), dk=american(1/d), starts=min(games[x['game']]['tip'] for x in c))
        if nm in old:
            have = {(x['kind'], x['who'], x['k']) for x in c}; gone = [x for x in old[nm]['legs'] if (x['kind'], x['who'], x['k']) not in have]
            was = {(x['kind'], x['who'], x['k']) for x in old[nm]['legs']}; new = [x['name'] for x in c if (x['kind'], x['who'], x['k']) not in was]; s['swap'] = []
            for i, x in enumerate(gone):
                y = byk.get((x['kind'], x['who'], x['k'])); be = 'are' if x['kind'] == 'W' else 'is'; why = status.get(x['who']) or status.get(x['name']) or (f"{be} at {100*y['q']:.0f}% now" if y else ('have' if x['kind'] == 'W' else 'has')+' no price right now')
                s['swap'].append(f"{x['name']} {why}"+(f", so {new[i]} is in." if i < len(new) else ', so that pick is off.'))
            if not s['swap']: del s['swap']
        out.append(s)
    return out


def listed(work):
    """What the injury report calls each player, by name."""
    out = {}
    for ln in (open(work+'/report.txt', encoding='utf-8') if os.path.exists(work+'/report.txt') else []):
        z = ln.split('|')
        for p in (z[2].split(';') if len(z) == 3 else []):
            m = re.match(r'\s*([^,]+),\s*(.+?)\s+(Out|Doubtful|Questionable|Probable|Available)\s*$', p)
            if m: out[plain(m[2]+m[1])] = m[3]
    return out


def one_game(g, said, now):
    """One game for the page: both chances and their average, one score that agrees with it, and every hurt player once."""
    k = g.get('dk') or {}; home = g['pick'] == g['home']; side = lambda v: v if home else 100-v; mine, by = side(g['chance']), g['by'] if home else -g['by']
    book = side(k['chance']) if k.get('chance') is not None else None; q = (mine+book)/2 if book is not None else mine   # closer than either alone on 15,046 past games
    sp = None if k.get('spread') is None else k['spread'] if home else -k['spread']; m = (by-sp)/2 if sp is not None else by; t = (g['total']+k['total'])/2 if k.get('total') is not None else g['total']   # averaged like the chance. On 2,945 past games it missed by 10.9 points, the same as DraftKings
    h, a = round((t+m)/2), round((t-m)/2)
    if (h > a) != (q >= 50) or h == a: a, h = (round(t/2-.5), round(t/2-.5)+1) if q >= 50 else (round(t/2-.5)+1, round(t/2-.5))   # the score never picks the other team
    hurt, seen = [], set()
    for w in g.get('wait') or []: hurt.append([w['team'], w['name'], w['status'][0].upper(), dict(i=round(side(w['if_in'])), o=round(side(w['if_out'])))]); seen.add(w['name'])
    for x in g.get('out', []):
        if x['name'] not in seen: hurt.append([x['team'], x['name'], 'D' if said.get(plain(x['name'])) == 'Doubtful' else 'O']); seen.add(x['name'])
    for x in g.get('maybe', []):
        if x['name'] not in seen: hurt.append([x['team'], x['name'], 'Q']); seen.add(x['name'])
    quiet = g.get('not_reported') or []
    for x in (g.get('may_sit') or []) if quiet else []:
        if x['name'] not in seen: hurt.append([x['team'], x['name'], 'R', dict(c=x['chance'])]); seen.add(x['name'])
    d = dict(away=g['away'], home=g['home'], away_name=g['away_name'], home_name=g['home_name'], tip=g['tip'], time=g['tip_text'], q=round(10*q), m=round(10*mine), b=None if book is None else round(10*book), score=[a, h], my=[round(by, 1), g['total']], dk=[sp, k.get('total')], by=g['ranges'], pick=g['pick'], hurt=hurt)
    if quiet: d['quiet'] = quiet
    if g.get('started') or when(g['tip']) <= now: d['st'] = 1
    return d


def nba(work, old):
    sheet = json.load(open(work+'/sheet.json')); trial = json.load(open(work+'/trial.json')) if os.path.exists(work+'/trial.json') else {'players': []}; now = dt.datetime.now(dt.timezone.utc)
    if sheet.get('date') != f'{now.astimezone(ET):%Y-%m-%d}': raise SystemExit("STOP: sheet.json isn't from today. Run sheet.py first.")
    T = {p['a']: p for p in trial['players']}; gid = {p['game']: p['gid'] for p in trial['players']}; names = {}; said = listed(work)
    try:
        import pandas as pd
        b = pd.read_parquet(work+'/season/box.parquet', columns=['athlete_id', 'athlete_display_name', 'team_abbreviation', 'game_id']); names = {int(r.athlete_id): (r.athlete_display_name, r.team_abbreviation) for r in b.sort_values('game_id').itertuples() if r.athlete_id == r.athlete_id}
    except Exception as e: print('note: no names from the season file', repr(e)[:90])
    games, wins, players, legs, miss, status = {}, [], [], [], [], {}
    for g in sheet.get('games', []):
        d = one_game(g, said, now)
        if d.get('st'):   # under way: what was said before it started stays as it was
            was = (old.get('games') or {}).get(g['id']) or {}; games[g['id']] = dict(was if 'score' in was else d, st=1); wins += [w for w in old.get('wins', []) if w[0] == g['id']]; players += [p for p in old.get('players', []) if p['g'] == g['id']]; continue
        games[g['id']] = d; quiet = d.get('quiet') or []; out = {x[1] for x in d['hurt'] if x[2] in 'OD'}; maybe = {x[1] for x in d['hurt'] if x[2] == 'Q'}; sit = {x[1] for x in d['hurt'] if x[2] == 'R'}; status.update({x: 'is out' for x in out}); q = d['q']/1000
        for t, p in ((g['away'], 1-q), (g['home'], q)):
            pr = (g.get('dk') or {}).get('win') if t == g['pick'] else None; wins.append([g['id'], t, round(1000*p), pr])
            if pr and p > .5 and (g.get('late') or 0) < 10: legs.append(dict(kind='W', who=t, team=t, game=g['id'], k=0, q=round(p, 3), dk=pr, name=g['home_name'] if t == g['home'] else g['away_name'], unfiled=bool(quiet)))
        got = props(gid[g['id']]) if g['id'] in gid else None
        if not got or not got[0]: miss.append(f"{g['away_name']} at {g['home_name']}"); continue
        main, more = got
        for a in dict.fromkeys(a for a, _ in main):
            p = T.get(a); nm, tm = (p['name'], p['team']) if p else names.get(a, (None, None))
            if not nm or tm not in (g['away'], g['home']): continue
            if nm in out: status[a] = 'is out'; continue
            row = dict(a=a, n=nm, t=tm, g=g['id']); s = 'Q' if nm in maybe else 'W' if nm in sit else ''
            if s: row['s'] = s; status[a] = 'is questionable now' if s == 'Q' else 'may rest tonight'
            for st, c in (('P', 'pts'), ('R', 'reb'), ('A', 'ast'), ('T', None)):
                if (a, st) not in main: continue
                line, po, pu = main[a, st]; own = (p.get('t_'+c) or p[c]) if p and c else None; ch = chances(st, line, po, pu, own); e = sum(ch); ch = ch[:max([i+1 for i, v in enumerate(ch) if v >= .02], default=1)]
                row[st] = dict(l=line, o=[po, pu], e=round(e, 1), b=round(book_average(st, line, po, pu), 2), q=[round(1000*v) for v in ch], d={str(k_): more[a, st, k_] for k_ in STEPS[st] if (a, st, k_) in more})
                if own: row[st]['m'] = round(own, 2)
                if not s: legs += [dict(kind=st, who=a, team=tm, game=g['id'], k=k_, q=round(ch[k_-1], 3), dk=more[a, st, k_], name=nm, unfiled=tm in quiet) for k_ in STEPS[st] if (a, st, k_) in more and k_ <= len(ch)]
            if any(x in row for x in 'PRAT'): players.append(row)
    sets = old.get('sets') or []; d = dict(games=games, wins=wins, players=players, sets=ready(legs, games, sets, status), missing=miss, news=sheet.get('injuries_text'), lines=sheet.get('lines_text'))
    early = (old.get('early') or [])+[dict({k: v for k, v in s.items() if k != 'swap'}, at=old.get('at')) for s in sets if when(s['starts']) <= now]   # parlays from earlier today that are already being played
    if early: d['early'] = early
    return d


def nfl_day(N, old, day):
    """Today's football games that have started stay on the sheet with what was said before they did."""
    have = {g['id'] for g in N['games']}; now = dt.datetime.now(dt.timezone.utc); gone = [dict(g, st=1) for g in (old or {}).get('games', []) if g['id'] not in have and g['day'] == day and when(g['tip']) <= now]; ids = {g['id'] for g in gone}
    if not ids: return N
    early = ((old or {}).get('early') or [])+[dict(s, day=d['day'], at=(old or {}).get('made_text')) for d in old.get('parlays', []) if d['day'] == day for s in d['sets'] if when(s['starts']) <= now and not any(s['starts'] == x['starts'] and s['name'] == x['name'] for x in (old.get('early') or []))]
    return dict(N, games=gone+N['games'], players=[p for p in old['players'] if p['g'] in ids]+N['players'], **({'early': early} if early else {}))


def tally(done):
    """The running count over every day scored so far."""
    D = [d for d in done.values() if d.get('sport') == 'nba' and d.get('games')]; out = dict(sets={}, cal=[[0, 0., 0] for _ in range(10)]); g = [x for d in D for x in d['games']]
    if g: k = [x for x in g if x.get('dk') is not None]; out.update(since=min(d['date'] for d in D), n=len(g), right=sum(x['hit'] for x in g), both=len(k), right_both=sum(x['hit'] for x in k), dk_right=sum(x['dk'] for x in k))
    for d in done.values():
        for s in d.get('sets', []):
            if s['hit'] is not None: t = out['sets'].setdefault(d['sport']+' '+s['name'], [0, 0, 0.]); t[0] += s['hit']; t[1] += 1; t[2] = round(t[2]+s['q']/100, 3)
        for i, c in enumerate(d.get('cal') or []): out['cal'][i] = [round(a+b, 3) for a, b in zip(out['cal'][i], c)]
    return out


def locked(results):
    """The 10 AM record kept on its own page: my locked winners and DraftKings' favorites at tip-off, on the same games."""
    R = [d for d in results.values() if d.get('status') == 'final' and d.get('my_right') is not None and d.get('close_right') is not None]
    if R: return dict(right=sum(r['my_right'] for r in R), dk=sum(r['close_right'] for r in R), of=len(R), since=min(r['date'] for r in R))


def make(work, opt):
    made = dt.datetime.now(ET); day = f'{made:%Y-%m-%d}'; doc = dict(date=day, made_at=f'{made.astimezone(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}', made_text=f'{made:%-I:%M %p}', tests=SET.get('tests'), links=SET['links'], spread=SET['spread'], fix=SET['fix'])
    past = saved(opt.get('prior')); old = past.get(day) or {}
    if opt.get('website'):
        try: web = next((d['data'] for d in map(json.loads, subprocess.run(['curl', '-sf', '--max-time', '40', opt['website']], capture_output=True, text=True).stdout.splitlines()) if d.get('id') == day), {})
        except (ValueError, KeyError, AttributeError): web = {}
        if (web.get('nba') or {}).get('games') and web.get('made_at', '') > old.get('made_at', ''):
            mine, n = old.get('nba') or {}, web['nba']; have = {p['g'] for p in n.get('players', [])}; n['players'] = n.get('players', [])+[p for p in mine.get('players', []) if p['g'] not in have]   # games this page saw before they started and the website didn't
            seen = {(s['name'], s['starts']) for s in (n.get('early') or [])+(n.get('sets') or [])}; now = dt.datetime.now(dt.timezone.utc); n['early'] = [s for s in (mine.get('early') or [])+[dict(s, at=mine.get('at') or old.get('made_text')) for s in mine.get('sets', []) if when(s['starts']) <= now] if (s['name'], s['starts']) not in seen]+(n.get('early') or [])
            old = web; print('STARTED FROM THE WEBSITE PICKS OF', web.get('made_text'))
    if os.path.exists(work+'/sheet.json'): doc['nba'] = dict(nba(work, dict(old.get('nba') or {}, at=(old.get('nba') or {}).get('at') or old.get('made_text'))), at=doc['made_text'])
    elif old.get('nba'): doc['nba'] = dict(old['nba'], at=old['nba'].get('at') or old.get('made_text')); print('THE NBA PART IS FROM', doc['nba']['at'])   # no new sheet this time: the last one stays, with its own time on it
    if os.path.exists(work+'/nfl.json'):
        N = json.load(open(work+'/nfl.json')); N = nfl_day(N, old.get('nfl'), day)
        if N.get('games'): doc['nfl'] = N
    else:   # football couldn't be read this time: keep the last one that worked, with its own time on it
        N = next((past[k]['nfl'] for k in sorted(past, reverse=True) if past[k].get('nfl')), None); now = dt.datetime.now(dt.timezone.utc)
        if N:
            go = {g['id'] for g in N['games'] if when(g['tip']) > now or g['day'] == day}; N = dict(N, games=[g for g in N['games'] if g['id'] in go], players=[x for x in N['players'] if x['g'] in go], parlays=[dict(d, sets=s) for d in N['parlays'] for s in [[x for x in d['sets'] if when(x['starts']) > now]] if s])
            if N['games']: doc['nfl'] = N; print('FOOTBALL IS FROM THE LAST RUN THAT COULD READ IT:', N.get('made_day'), N.get('made_text'))
    done = saved(opt.get('done'))
    for f in glob.glob((opt.get('out') or work+'/out_picks')+'/*.json'): done.setdefault(os.path.basename(f)[:-5], json.load(open(f)))
    doc['tally'] = tally(done); doc['locked'] = locked(saved(opt.get('results')))
    sets = [dict(sport='nba', day=day, **s) for s in (doc.get('nba') or {}).get('sets', []) if when(s['starts']) > made]+[dict(sport='nfl', day=d['day'], **s) for d in (doc.get('nfl') or {}).get('parlays', []) for s in d['sets']]; up = lambda k: [g for g in ((doc.get(k) or {}).get('games') or {}).values()] if k == 'nba' else (doc.get(k) or {}).get('games', [])
    json.dump(doc, open(work+'/picks.json', 'w'), ensure_ascii=False, separators=(',', ':')); print(f"PICKS {day}, {doc['made_text']} ET: {sum(not g.get('st') for g in up('nba'))} NBA games still to come of {len(up('nba'))}, {len((doc.get('nba') or {}).get('players', []))} players, {sum(not g.get('st') for g in up('nfl'))} NFL games, {os.path.getsize(work+'/picks.json')//1024} KB")
    if (doc.get('nba') or {}).get('missing'): print('NO PLAYER PRICES YET:', '; '.join(doc['nba']['missing']))
    for s in sets:
        print(f"  {s['day']} {s['sport'].upper()} {s['name']}: {whole(s['q'])}% to hit, needs {s['fair']:+d}"+(f", DraftKings about {s['dk']:+d}" if s.get('dk') else '')); print('     ', '; '.join(f"{x['name']} {text(x)} {whole(100*x['q'])}%" for x in s['legs'])); [print('      changed since this morning:', w) for w in s.get('swap', [])]
    print(f'SAVE PICKS picks/{day} {os.path.abspath(work)}/picks.json')
    if sets: f = f'{work}/picks_said.json'; json.dump(dict(date=day, made_at=doc['made_at'], sets=sets), open(f, 'w'), ensure_ascii=False, separators=(',', ':')); print(f'SAVE PICKS ONCE picks_said/{day}-{made:%H%M} {os.path.abspath(f)}')


def outcomes(work, days):
    """What happened: every NBA player's line and winner, every NFL touchdown, for the days asked about."""
    import pandas as pd
    nba_, nfl_ = {}, {}
    try:
        b = pd.read_parquet(work+'/season/box.parquet', columns=['game_date', 'athlete_id', 'team_abbreviation', 'opponent_team_abbreviation', 'home_away', 'minutes', 'points', 'rebounds', 'assists', 'three_point_field_goals_made', 'team_winner', 'team_score', 'opponent_team_score'])
        for r in b[b.game_date.astype(str).isin(days)].itertuples():
            home = r.home_away == 'home'; g = (str(r.game_date), f'{r.opponent_team_abbreviation}-{r.team_abbreviation}' if home else f'{r.team_abbreviation}-{r.opponent_team_abbreviation}'); n = nba_.setdefault(g, {}); n['W', r.team_abbreviation] = bool(r.team_winner)
            if r.team_score == r.team_score and r.opponent_team_score == r.opponent_team_score: n['final'] = [int(r.opponent_team_score), int(r.team_score)] if home else [int(r.team_score), int(r.opponent_team_score)]
            if r.minutes and r.minutes > 0: n[int(r.athlete_id)] = dict(P=int(r.points), R=int(r.rebounds), A=int(r.assists), T=int(r.three_point_field_goals_made))
    except Exception as e: print('note: no NBA box scores', repr(e)[:90])
    try:
        p = sorted(glob.glob(work+'/nfl/play_by_play_*.parquet'))[-1]; y = p[-12:-8]; P = pd.read_parquet(p, columns=['game_id', 'game_date', 'home_team', 'away_team', 'td_player_id', 'touchdown', 'two_point_attempt', 'rusher_player_id', 'receiver_player_id', 'desc']); S = pd.read_parquet(f'{work}/nfl/snap_counts_{y}.parquet', columns=['game_id', 'pfr_player_id', 'offense_snaps']); R = pd.read_parquet(f'{work}/nfl/roster_weekly_{y}.parquet', columns=['gsis_id', 'pfr_id']).dropna().drop_duplicates('pfr_id').set_index('pfr_id').gsis_id; B = {'WAS': 'WSH', 'LA': 'LAR'}
        for g, z in P[P.game_date.astype(str).isin(days)].groupby('game_id'):
            if not z.desc.astype(str).str.contains('END GAME').any(): continue
            s = S[(S.game_id == g) & (S.offense_snaps > 0)]
            if not len(s): continue   # snap counts come a little later than the plays
            a, h = z.away_team.iloc[0], z.home_team.iloc[0]; n = nfl_.setdefault((str(z.game_date.iloc[0]), f'{B.get(a, a)}-{B.get(h, h)}'), {}); n['played'] = set(s.pfr_player_id.map(R).dropna()) | set(z.rusher_player_id.dropna()) | set(z.receiver_player_id.dropna()); n['td'] = set(z[(z.touchdown == 1) & (z.two_point_attempt != 1)].td_player_id.dropna())
    except Exception as e: print('note: no NFL results', repr(e)[:90])
    return nba_, nfl_


def night(day, doc, sheet, N, late):
    """One finished NBA day: every winner and player as the page last had them before the start, beside what happened. None while a game's numbers are missing."""
    games, rows, cal = [], [], [[0, 0., 0] for _ in range(10)]; G = (doc.get('nba') or {}).get('games') or {}
    if not any('score' in g for g in G.values()):   # the days before the sheet had picks: my own winners and averages
        G = {}
        for g in sheet.get('games', []): d = one_game(g, {}, when(g['tip'])); x = g['chance'] if g['pick'] == g['home'] else 100-g['chance']; G[g['id']] = d if day >= AVERAGED else dict(d, q=round(10*x), score=[g['away_pts'], g['home_pts']])
    for i, g in sorted(G.items(), key=lambda z: z[1]['tip']):
        f = (N.get((day, i)) or {}).get('final')
        if not f and late: continue   # put off to another day
        if not f: return None
        home = g['q'] >= 500; won = f[1] > f[0]; games.append(dict(a=g['away'], h=g['home'], an=g['away_name'], hn=g['home_name'], pick=g['home'] if home else g['away'], q=round(max(g['q'], 1000-g['q'])/10), said=g['score'], final=f, hit=int(home == won), dk=None if g.get('b') is None else int((g['b'] >= 500) == won)))
    P = (doc.get('nba') or {}).get('players') or []; ids = {}
    for p in P:
        got = (N.get((day, p['g'])) or {}).get(p['a']); e = [round(sum(p[s]['q'])/1000, 1) if s in p and 'e' not in p[s] else (p.get(s) or {}).get('e') for s in 'PRAT']
        if not any(v is not None for v in e): continue
        rows.append([p['n'], p['t'], e, None if not got else [got[s] for s in 'PRAT']])
        for s in 'PRAT' if got else '':
            for k in STEPS[s]:
                q = ((p.get(s) or {}).get('q') or [])[k-1:k]
                if q: c = cal[min(9, q[0]//100)]; c[0] += 1; c[1] += q[0]/1000; c[2] += got[s] >= k
    if not P:
        for p in sheet.get('players', []): ids[p['name'], p['team']] = p
    return dict(games=games, rows=rows, cal=[[c[0], round(c[1], 3), c[2]] for c in cal], left=ids)


def score(work, outdir, said, done, opt):
    os.makedirs(outdir, exist_ok=True); docs = sorted(saved(said).values(), key=lambda d: d['made_at']); D = saved(done); past, sheets = saved(opt.get('picks')), saved(opt.get('sheets')); today = f'{dt.datetime.now(ET):%Y-%m-%d}'; by = {}
    for d in docs:
        for s in d['sets']: by.setdefault((s['sport'], s['day'], s['name']), []).append((d['made_at'], s))
    take = {}
    for k, v in by.items():
        for i, (m, s) in enumerate(v):
            if m < s['starts'] and (i+1 == len(v) or v[i+1][0] >= s['starts']): take.setdefault((k[0], k[1]), []).append(s)   # the last one posted before its first game counts
    for d in set(past) | set(sheets):   # a day with games and no parlays is scored too
        if ((past.get(d) or {}).get('nba') or {}).get('games') or (sheets.get(d) or {}).get('games'): take.setdefault(('nba', d), [])
        if any(g['day'] == d for g in ((past.get(d) or {}).get('nfl') or {}).get('games', [])): take.setdefault(('nfl', d), [])
    want = {k: v for k, v in take.items() if k[1] < today and f'{k[1]}-{k[0]}' not in D}; saves = []
    if want:
        N, F = outcomes(work, {k[1] for k in want}); names = None
        for (sport, day), sets in sorted(want.items()):
            out, ready_, late = [], True, day < f'{dt.datetime.now(ET)-dt.timedelta(days=3):%Y-%m-%d}'
            for s in sets:
                L = []
                for x in s['legs']:
                    g = (N if sport == 'nba' else F).get((day, x['game']))
                    if not g and not late: ready_ = False; break
                    g = g or dict(played=(), td=()); h = (None if ('W', x['who']) not in g else int(g['W', x['who']])) if x['kind'] == 'W' else (None if x['who'] not in g['played'] else int(x['who'] in g['td'])) if x['kind'] == 'TD' else None if x['who'] not in g else int(g[x['who']][x['kind']] >= x['k'])
                    got = None if x['kind'] in ('W', 'TD') or x['who'] not in g else int(g[x['who']][x['kind']]); L.append(dict(name=x['name'], what=text(x), q=round(100*x['q']), hit=h, **({'got': got} if got is not None else {})))
                if not ready_: break
                live = [x['hit'] for x in L if x['hit'] is not None]; out.append(dict(name=s['name'], q=s['q'], dk=s.get('dk'), fair=s['fair'], starts=s['starts'], legs=L, hit=None if not live else int(all(live)), short=sum(1 for x in live if not x)))
            doc = dict(date=day, sport=sport, sets=sorted(out, key=lambda s: (s['starts'], ['Safer', 'Middle', 'Long shot', 'Two scorers', 'Three scorers', 'Four scorers'].index(s['name']))))
            if ready_ and sport == 'nba':
                n = night(day, past.get(day) or {}, sheets.get(day) or {}, N, late)
                if n is None: ready_ = False
                else:
                    left = n.pop('left')
                    if left:   # no player lines were saved that day: my averages, matched by name
                        if names is None:
                            import pandas as pd
                            b = pd.read_parquet(work+'/season/box.parquet', columns=['athlete_id', 'athlete_display_name', 'game_id']); names = {plain(r.athlete_display_name): int(r.athlete_id) for r in b.sort_values('game_id').itertuples() if r.athlete_id == r.athlete_id}
                        for p in left.values(): got = (N.get((day, p['game'])) or {}).get(names.get(plain(p['name']))); n['rows'].append([p['name'], p['team'], [p['pts'], p['reb'], p['ast'], None], None if not got else [got[s] for s in 'PRAT']])
                    doc.update(games=n['games'], rows=sorted(n['rows'], key=lambda r: -(r[2][0] or 0)), cal=n['cal'])
            if ready_ and sport == 'nfl':
                f = (past.get(day) or {}).get('nfl') or {}; G = {g['id']: g for g in f.get('games', []) if g['day'] == day}; rows = []
                if any((day, i) not in F for i in G) and not late: ready_ = False
                else:
                    for p in f.get('players', []):
                        if p['g'] in G and p['a'] in (F.get((day, p['g'])) or {}).get('played', ()): rows.append([p['n'], p['t'], p['q'], int(p['a'] in F[day, p['g']]['td'])])
                    doc['rows'] = sorted(rows, key=lambda r: -r[2])[:40]; top = doc['rows'][:20]
                    if top: doc['top'] = [len(top), round(sum(r[2] for r in top)/1000, 1), sum(r[3] for r in top)]
            if not ready_: print(f'NOT YET: {day} {sport.upper()} box scores are not all in'); continue
            f = f'{outdir}/{day}-{sport}.json'; json.dump(doc, open(f, 'w'), ensure_ascii=False, separators=(',', ':')); saves.append(dict(op='set', path=f'picks_results/{day}-{sport}', file_path=os.path.abspath(f))); D[f'{day}-{sport}'] = doc
            print(f'SCORED {day} {sport.upper()}:', '; '.join(([f"{sum(x['hit'] for x in doc['games'])} of {len(doc['games'])} winners right"] if doc.get('games') else [])+[f"{s['name']} {'hit' if s['hit'] else 'void' if s['hit'] is None else str(s['short'])+' short'}" for s in doc['sets']]) or 'nothing was up that day')
    t = tally(D)
    if t.get('n'): print(f"WINNERS SO FAR: {t['right']} of {t['n']} since {t['since']}. On the {t['both']} with a DraftKings price I had {t['right_both']} and its favorites {t['dk_right']}")
    if t['sets']: print('PARLAYS SO FAR:', '; '.join(f'{k[:3].upper()} {k[4:]} {v[0]} of {v[1]}, expected {v[2]:.1f}' for k, v in t['sets'].items()))
    if saves: print('SAVE THESE'); print(json.dumps(saves))


if __name__ == '__main__':
    a = sys.argv[2:]; i = next((i for i, x in enumerate(a) if x.startswith('--')), len(a)); opt = {a[j][2:]: a[j+1] for j in range(i, len(a)-1, 2)}; a = a[:i]
    if sys.argv[1] == 'make': make(a[0], opt)
    elif sys.argv[1] == 'score': score(a[0], a[1], a[2] if len(a) > 2 else None, a[3] if len(a) > 3 else None, opt)
