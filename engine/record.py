"""The permanent record: lock at 10 a.m., update after confirmed lineups, score the next morning, report every Monday.

python3 record.py start  WORK                 download this season's files, build today's numbers, say what to read next
python3 record.py lock   WORK                 WORK/report.txt + WORK/lines.txt -> today's original predictions (refuses before 10:00 a.m. Eastern and if today is already locked)
python3 record.py gather WORK FILE ...        takes the files that db_list saved (any order), sorts them into WORK/record and checks them: originals untouched, fingerprints match, what is still open today
python3 record.py lineups WORK ORL-CHA ...    WORK/lineups.txt -> a separate, later prediction for those games
python3 record.py score  WORK                 scores every locked game that has finished and has no result yet
python3 record.py week   WORK                 report on the last finished Monday to Sunday, once
Pretend money only."""
import datetime as dt, glob, hashlib, json, os, pickle, sys, time, urllib.request
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
import model, tuned
from model import Phi, chance, key

ET, STAKE = ZoneInfo('America/New_York'), 100
TEAMS = {1: ('ATL', 'ATL', 'Atlanta Hawks', 'Hawks'), 2: ('BOS', 'BOS', 'Boston Celtics', 'Celtics'), 3: ('NO', 'NOP', 'New Orleans Pelicans', 'Pelicans'), 4: ('CHI', 'CHI', 'Chicago Bulls', 'Bulls'), 5: ('CLE', 'CLE', 'Cleveland Cavaliers', 'Cavaliers'), 6: ('DAL', 'DAL', 'Dallas Mavericks', 'Mavericks'), 7: ('DEN', 'DEN', 'Denver Nuggets', 'Nuggets'), 8: ('DET', 'DET', 'Detroit Pistons', 'Pistons'), 9: ('GS', 'GSW', 'Golden State Warriors', 'Warriors'), 10: ('HOU', 'HOU', 'Houston Rockets', 'Rockets'),
         11: ('IND', 'IND', 'Indiana Pacers', 'Pacers'), 12: ('LAC', 'LAC', 'LA Clippers', 'Clippers'), 13: ('LAL', 'LAL', 'Los Angeles Lakers', 'Lakers'), 14: ('MIA', 'MIA', 'Miami Heat', 'Heat'), 15: ('MIL', 'MIL', 'Milwaukee Bucks', 'Bucks'), 16: ('MIN', 'MIN', 'Minnesota Timberwolves', 'Timberwolves'), 17: ('BKN', 'BKN', 'Brooklyn Nets', 'Nets'), 18: ('NY', 'NYK', 'New York Knicks', 'Knicks'), 19: ('ORL', 'ORL', 'Orlando Magic', 'Magic'), 20: ('PHI', 'PHI', 'Philadelphia 76ers', '76ers'),
         21: ('PHX', 'PHX', 'Phoenix Suns', 'Suns'), 22: ('POR', 'POR', 'Portland Trail Blazers', 'Trail Blazers'), 23: ('SAC', 'SAC', 'Sacramento Kings', 'Kings'), 24: ('SA', 'SAS', 'San Antonio Spurs', 'Spurs'), 25: ('OKC', 'OKC', 'Oklahoma City Thunder', 'Thunder'), 26: ('UTAH', 'UTA', 'Utah Jazz', 'Jazz'), 27: ('WSH', 'WAS', 'Washington Wizards', 'Wizards'), 28: ('TOR', 'TOR', 'Toronto Raptors', 'Raptors'), 29: ('MEM', 'MEM', 'Memphis Grizzlies', 'Grizzlies'), 30: ('CHA', 'CHA', 'Charlotte Hornets', 'Hornets')}
AB, NICK = {t: v[0] for t, v in TEAMS.items()}, {t: v[3] for t, v in TEAMS.items()}; FIND = {}
for _t, _v in TEAMS.items():
    for _s in _v+(_v[2].replace('LA ', 'Los Angeles '), _v[2].replace('Los Angeles ', 'LA ')): FIND[''.join(c for c in _s.lower() if c.isalnum())] = _t
team = lambda s: FIND.get(''.join(c for c in str(s).lower() if c.isalnum()))
now = lambda: dt.datetime.now(dt.timezone.utc); clock = lambda d: d.astimezone(ET).strftime('%-I:%M %p'); stamp = lambda d: d.astimezone(ET).strftime('%Y-%m-%d %-I:%M %p ET'); utc = lambda d: d.astimezone(dt.timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')
r1 = lambda v, k=1: None if v is None or v != v else round(float(v), k); pct = lambda p: r1(100*float(p)); implied = lambda x: None if x is None else 100/(100+x) if x > 0 else -x/(100-x)
def stop(msg): print('STOP:', msg); sys.exit(2)
def plain(o): return {k: plain(v) for k, v in o.items()} if isinstance(o, dict) else [plain(v) for v in o] if isinstance(o, (list, tuple)) else int(o) if isinstance(o, float) and o == int(o) else o
def sha(o): return hashlib.sha256(json.dumps(plain(o), sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()   # 71.0 and 71 are the same number once saved


def saved(work, name):
    """Documents as read back from the record page: {id: (data, version)}."""
    out = {}; p = os.path.join(work, 'record', name+'.jsonl')
    if os.path.exists(p):
        for ln in open(p, encoding='utf-8'):
            ln = ln.strip()
            if ln.startswith('{'):
                d = json.loads(ln)
                if 'id' in d and 'data' in d: out[d['id']] = (d['data'], d.get('version'))
    return out


def put(work, step, docs):
    """docs: [(collection, id, fields)]. Writes one file per document and prints the exact list for the save call."""
    folder = os.path.join(work, 'out', step); os.makedirs(folder, exist_ok=True); files = []
    for c, i, d in docs: p = os.path.join(folder, f'{c}__{i}.json'); json.dump(d, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=0); files.append(dict(op='set', path=f'data/record/{c}/{i}', file_path=os.path.abspath(p)))
    for k in range(0, len(files), 50): print(f'\nSAVE CALL {k//50+1} (db_write_files, files =)'); print(json.dumps(files[k:k+50], separators=(',', ':')))


def load(work):
    p = os.path.join(work, 'built.pkl')
    if not os.path.exists(p): stop('run "start" first')
    return pickle.load(open(p, 'rb'))


# ------------------------------------------------------------------ reading what was copied from the league and the odds page
class Names:
    """Finds a player on a team from however his name is spelled."""
    def __init__(self, S):
        day = S.g.set_index('game_id').date; b = S.box.assign(day=S.box.game_id.map(day)).sort_values(['day', 'game_id']); self.name, tm = dict(zip(b.a, b.name)), dict(zip(b.a, b.team)); self.by = {}   # by date: game numbers are not in order, so a traded player would land on his old team
        for a, t in tm.items(): self.by.setdefault(t, []).append(a)
    def find(self, t, first, last):
        ids = self.by.get(t, []); k = key(f'{first} {last}'); hit = [a for a in ids if key(self.name[a]) == k]
        if not hit: w = ''.join(sorted(k)); hit = [a for a in ids if ''.join(sorted(key(self.name[a]))) == w]
        if not hit: ln, f = key(last), key(first)[:1]; hit = [a for a in ids if key(self.name[a]).endswith(ln) and key(self.name[a])[:1] == f and ln]
        return hit[0] if len(hit) == 1 else None


STATUS = {'O': 'O', 'OUT': 'O', 'D': 'D', 'DOUBTFUL': 'D', 'Q': 'Q', 'QUESTIONABLE': 'Q', 'P': 'P', 'PROBABLE': 'P', 'A': 'A', 'AVAILABLE': 'A'}


def read_report(path, names, playing, day):
    """First line: the date and time printed on the report. Then one line per team and date:
    MM/DD/YYYY | Team | Last, First Out; Last, First Questionable; ...     (or one player a line: MM/DD/YYYY | Team | Last, First | Status)
    MM/DD/YYYY | Team | NOT YET SUBMITTED        MM/DD/YYYY | Team | NONE LISTED
    Rows for other days are left out. Every team playing today needs a line."""
    rows = [q.strip() for q in open(path, encoding='utf-8') if q.strip()]; head = rows[0]; rep, unknown, seen, listed = {t: {} for t in playing}, [], 0, set(); d = pd.Timestamp(day); want = d.strftime('%m/%d/%Y')
    if '|' in head: stop('the first line of report.txt must be the date and time printed on the report')
    if d.strftime('%m/%d/%y') not in head and want not in head: stop(f'this injury report is not from {want}: {head}')
    for q in rows[1:]:
        c = [v.strip() for v in q.split('|')]
        if len(c) < 3 or not c[0][:1].isdigit(): stop(f'row not understood in the injury report: {q}')
        if c[0] != want: continue
        t = team(c[1])
        if t is None: stop(f'team not recognized in the injury report: {q}')
        if t not in rep: continue
        listed.add(t)
        if 'NOT YET' in c[2].upper():
            if not rep[t]: rep[t] = None
            continue
        if c[2].upper().startswith('NONE'): continue
        if rep[t] is None: rep[t] = {}
        for who in ([(c[2], c[3])] if len(c) > 3 else [tuple(v.strip().rsplit(' ', 1)) for v in c[2].split(';') if v.strip()]):
            s = STATUS.get(who[1].strip(' .()').upper()) if len(who) == 2 else None
            if s is None or ',' not in who[0]: stop(f'not understood, "Last, First Status" expected: {" ".join(who)} ({AB[t]})')
            last, _, first = who[0].partition(','); a = names.find(t, first.strip(), last.strip()); seen += 1
            if a is None:
                k = key(f'{first} {last}'); other = [q2 for q2 in playing if q2 != t and any(key(names.name[z]) == k for z in names.by.get(q2, []))]
                if other: print(f'CHECK THE TEAM: {first.strip()} {last.strip()} is written under {AB[t]} but last played for {AB[other[0]]}, also playing today. Rows at the top of a page still belong to the last team of the page before. If that is the slip, fix report.txt and run this again before saving. If he changed teams, go on.')
                unknown.append(f'{first.strip()} {last.strip()} ({AB[t]}, {who[1]})')
            else: rep[t][a] = s
    gone = [AB[t] for t in playing if t not in listed]
    if gone: stop(f"no line in report.txt for {', '.join(gone)}. Look at the report again and add each one: its players, or '{want} | TEAM | NOT YET SUBMITTED', or '{want} | TEAM | NONE LISTED' if the report shows the team with nobody listed.")
    if seen == 0: stop('no injury rows for today; read the report again')
    return head, rep, unknown, seen


def num(s):
    s = str(s).strip().upper().replace('−', '-')
    if s in ('EVEN', 'EV'): return 100.
    if s in ('PK', 'PICK'): return 0.
    try: return float(s.lstrip('OU+'))
    except ValueError: return None


def read_lines(path, games):
    """First line: read at H:MM AM. Then link names copied from ESPN's odds page in page order: away spread, over, away moneyline, home spread, under, home moneyline."""
    want = {(r.away, r.home): r.game_id for r in games.itertuples()}; out, warn, cur, total = {}, [], [], []; rows = [q.strip().strip('-').strip() if q.strip().startswith('- ') else q.strip() for q in open(path, encoding='utf-8') if q.strip()]; seen = []; when = next((q[7:].strip(' :') for q in rows if q.lower().startswith('read at')), None)
    for q in rows:
        c = [v.strip() for v in q.split(',')]
        if len(c) < 3: continue
        if c[0].lower() == 'total' and len(c) >= 4: total.append((c[1].lower(), num(c[2]), num(c[3]))); continue
        t = team(c[0])
        if t is None: warn.append(f'row not used: {q}'); continue
        if not seen or seen[-1]['t'] != t: seen.append(dict(t=t, tot=None));
        if c[1].lower().startswith('spread') and len(c) >= 4: seen[-1]['sp'], seen[-1]['pr'] = num(c[2]), num(c[3])
        elif c[1].lower().startswith('moneyline'): seen[-1]['ml'] = num(c[2])
        if total: seen[-1]['tot'] = total[-1]; total = []
    for a, h in zip(seen, seen[1:]):
        g = want.get((a['t'], h['t']))
        if g is None or g in out: continue
        d = dict(line_home=h.get('sp'), line_home_price=h.get('pr'), line_away_price=a.get('pr'), moneyline_home=h.get('ml'), moneyline_away=a.get('ml'), total_line=(a['tot'] or h['tot'] or (0, None, None))[1]); lab = f"{AB[a['t']]} at {AB[h['t']]}"
        if a.get('sp') is None or h.get('sp') is None: warn.append(f'{lab}: no spread posted')
        elif abs(a['sp']+h['sp']) > .01: stop(f"{lab}: the two spreads do not mirror each other ({a['sp']} and {h['sp']}). Copy that game again.")
        if a.get('tot') and h.get('tot') and a['tot'][1] != h['tot'][1]: stop(f'{lab}: over and under numbers differ. Copy that game again.')
        if d['moneyline_home'] is not None and d['moneyline_away'] is not None and d['line_home'] is not None:
            p, q = implied(d['moneyline_home']), implied(d['moneyline_away']); m = p/(p+q); s = float(chance(-d['line_home'], (0.0, .1495)))
            if not .99 < p+q < 1.13: stop(f'{lab}: moneylines do not fit together ({p+q:.2f}). Copy that game again.')
            if abs(m-s) > .10: stop(f'{lab}: moneyline ({100*m:.0f}%) and spread ({100*s:.0f}%) disagree. Copy that game again.')
        for k in ('line_home_price', 'line_away_price'):
            if d[k] is not None and not (-200 <= d[k] <= -100 or 100 <= d[k] <= 200): stop(f'{lab}: odd spread price {d[k]}. Copy that game again.')
        out[g] = d
    for (a, h), g in want.items():
        if g not in out: warn.append(f'{AB[a]} at {AB[h]}: no line found')
    return out, warn, when


# ------------------------------------------------------------------ steps
def start(work, day=None, folder=None):
    os.makedirs(os.path.join(work, 'record'), exist_ok=True); day = day or now().astimezone(ET).strftime('%Y-%m-%d'); season = folder or os.path.join(work, 'season')
    if not folder: print('downloaded', model.download(season))
    B = model.build(season, day); B['built_at'] = utc(now()); pickle.dump(B, open(os.path.join(work, 'built.pkl'), 'wb')); S = B['S']; print('\nTODAY', day, pd.Timestamp(day).day_name(), '| clock', stamp(now()))
    if S.unfinished: print('CAUTION: earlier games still not final in the data:', '; '.join(S.unfinished))
    if S.no_box or S.no_plays: print('CAUTION: finished games without a box score', S.no_box, 'or play-by-play', S.no_plays)
    if B['games'] is None: print('NO GAMES TODAY'); return B
    t = B['games']; print(f"GAMES {len(t)} | results used through {B['through']}"); slots = {}
    for r in t.itertuples(): tip = pd.Timestamp(r.tip).tz_convert(ET); slots.setdefault(tip, []).append(f'{AB[r.away]}-{AB[r.home]}'); print(f'  {AB[r.away]} at {AB[r.home]}  {tip.strftime("%-I:%M %p")} ET')
    print('LINEUP CHECKS (25 minutes before each tip)'); [print(f"  {(k-pd.Timedelta(minutes=25)).strftime('%Y-%m-%dT%H:%M:%S')}[America/New_York]  {' '.join(v)}") for k, v in sorted(slots.items())]
    d = pd.Timestamp(day); print(f"LINEUP FILE https://stats.nba.com/js/data/leaders/00_daily_lineups_{d.strftime('%Y%m%d')}.json"); print(f"INJURY REPORT https://ak-static.cms.nba.com/referee/injury/Injury-Report_{day}_HH_MMAM.pdf (one every 15 minutes, for example {day}_10_00AM or {day}_09_45AM)"); return B


def tip_of(r): return pd.Timestamp(r.tip).tz_convert('UTC').to_pydatetime()


def player_rows(x, t):
    out = []
    for q in (t.away, t.home):
        z = x[(x.game_id == t.game_id) & (x.team == q)].sort_values('e', ascending=False)
        for p in z.itertuples():
            if p.will_play < .1 and not p.status: continue
            d = dict(team=AB[q], player=p.name, id=int(p.a), status={'O': 'Out', 'D': 'Doubtful', 'Q': 'Questionable', 'P': 'Probable', 'A': 'Available', 'S': 'Starting', '?': 'Not reported yet', '': ''}[p.status], chance=round(100*p.will_play))
            if p.will_play >= .1: d.update(min=r1(p.if_plays), pts=r1(p.pts), lo=int(p.lo), hi=int(p.hi), reb=r1(p.reb), ast=r1(p.ast), avg=r1(p.avg_pts), **(dict(min1=r1(p.first_min), pts1=r1(p.first_pts)) if hasattr(p, 'first_pts') and p.first_pts == p.first_pts else {}))
            out.append(d)
    return out


def lock(work, at=None, note='', players_at=None):
    B = load(work); day = B['day']; days = saved(work, 'days'); at = at or now()
    if day in days: print(f"ALREADY LOCKED: {day} was locked at {days[day][0].get('locked_at')}. Originals are never written twice. Go on to the lineup checks."); return
    if at.astimezone(ET).strftime('%H:%M') < '10:00' and at.astimezone(ET).strftime('%Y-%m-%d') == day: stop(f'too early: it is {clock(at)} and the lock is at 10:00 AM Eastern. Wait, then read the lines and the report and run this again.')
    if B['games'] is None: stop('no games today')
    S, names = B['S'], Names(B['S']); g = B['games']; playing = set(g.home)|set(g.away); notes = [note] if note else []; late = [r for r in g.itertuples() if tip_of(r) <= at]
    rp = os.path.join(work, 'report.txt'); lp = os.path.join(work, 'lines.txt')
    if os.path.exists(rp): head, rep, unknown, seen = read_report(rp, names, playing, day)
    else: head, rep, unknown, seen = 'not read', {t: None for t in playing}, [], 0; notes.append('The injury report could not be read, so last game stands in for it.')
    lines, warn, when = read_lines(lp, g) if os.path.exists(lp) else ({}, ['no lines were read'], None); t, x = model.with_report(B, rep); P, D = model.plans(); C = P['curves']; docs, table = [], []
    if late: notes.append('Not locked because they had already started: '+', '.join(f'{AB[r.away]} at {AB[r.home]}' for r in late))
    prev = sorted(k for k in days if k < day); before = days[prev[-1]][0]['fingerprint'] if prev else 'first day'
    for r in t.itertuples():
        if tip_of(r) <= at: continue
        L = lines.get(r.game_id, {}); lh = L.get('line_home'); n = None if lh is None else -lh; own = float(r.own); gid = f'{day}-{AB[r.away]}-{AB[r.home]}'
        d = dict(date=day, game=f'{AB[r.away]} at {AB[r.home]}', away=AB[r.away], home=AB[r.home], away_team=NICK[r.away], home_team=NICK[r.home], espn_id=int(r.game_id), tip_et=clock(tip_of(r)), tip_utc=utc(tip_of(r)), locked_at=stamp(at), locked_at_utc=utc(at), injury_report=head, results_through=B['through'], book='DraftKings, as shown by ESPN' if L else 'no line read', lines_read_at=when if L else None, **{k: L.get(k) for k in ('line_home', 'line_home_price', 'line_away_price', 'moneyline_home', 'moneyline_away', 'total_line')},
                 my_home_margin=r1(r.mine, 2), my_home_win_pct=pct(r.chance), my_home_score=r1(r.home_pts), my_away_score=r1(r.away_pts), my_home_margin_before_report=r1(r.before_report, 2), my_home_win_pct_before_report=pct(r.chance_before_report), old_rating_home_margin=r1(own, 2), old_rating_home_win_pct=pct(r.chance_old), pick=AB[r.home] if r.chance > .5 else AB[r.away], pick_win_pct=pct(max(r.chance, 1-r.chance)))
        d.update(part_players_and_rating=r1(r.base, 2), part_fatigue=r1(r.part_fatigue, 2), part_matchups=r1(r.part_matchups, 2), part_shot_quality=r1(r.part_shot_quality, 2), part_coaching=r1(r.part_coaching, 2), part_tactics=r1(r.part_tactics, 2), part_injury_report=r1(r.part_injuries, 2), part_race=r1(r.part_race, 2), version=tuned.plan()['name'], first_home_margin=r1(r.first, 2), first_home_win_pct=pct(r.first_chance))
        if n is not None:
            gap = float(r.mine)-n; home = gap > 0; price = L['line_home_price'] if home else L['line_away_price']; side_line = lh if home else -lh; mh, ma = implied(L.get('moneyline_home')), implied(L.get('moneyline_away'))
            d.update(market_home_win_pct=pct(mh/(mh+ma)) if mh and ma else pct(chance(n, C['open'])), control_home_win_pct=pct(.9*float(chance(n, (0.00809, 0.14034)))+.1*Phi(own/13.3)), mix_home_win_pct=pct(chance(n+P['weight_beside_open']*(float(r.first)-n), C['mix'])), gap_points=r1(gap, 2), side=AB[r.home] if home else AB[r.away], side_line=side_line, side_cover_pct=pct(Phi(D['cover']['weight']*abs(gap)/D['cover']['spread_of_results'])), test_bet='yes' if abs(gap) >= D['call']['gap'] else 'no', test_bet_price=price, test_bet_stake=STAKE if abs(gap) >= D['call']['gap'] else 0)
        else: d.update(test_bet='no line', test_bet_stake=0)
        rows = player_rows(x, r); docs += [('games', gid, d), ('players', gid, dict(date=day, game=d['game'], made_at=stamp(players_at or at), injury_report=head, players=len(rows), rows=json.dumps(rows, ensure_ascii=False, separators=(',', ':'))))]; table.append(d)
    if not table: stop('every game today has already started; nothing was locked')
    body = sorted((c, i, sha(f)) for c, i, f in docs); fp = sha([before, body]); docs.append(('days', day, dict(date=day, weekday=pd.Timestamp(day).day_name(), games=len(table), locked_at=stamp(at), locked_at_utc=utc(at), injury_report=head, results_through=B['through'], test_bets=sum(q['test_bet'] == 'yes' for q in table), version=tuned.plan()['name'], note=' '.join(notes), program=program(), previous_fingerprint=before, fingerprint=fp)))
    print('LOCKED', stamp(at), '| injury report', head, f'({seen} rows for teams playing)', '| results through', B['through']); [print('  note:', w) for w in warn+notes]
    if unknown: print('  listed but no minutes on record this season (no effect):', '; '.join(unknown))
    q = [f'{AB[k]}' for k, v in rep.items() if v is None]
    if q: print('  teams that had not reported yet:', ', '.join(q))
    fmt = lambda v: '' if v is None else f'{v:+g}'; print(f"\n{'game':14s}{'tip':>9s}{'line':>12s}{'mine':>12s}{'pick':>6s}{'win%':>7s}{'book%':>7s}{'control%':>9s}  test bet")
    for d in table: hm, ln = d['my_home_margin'], d['line_home']; print(f"{d['game']:14s}{d['tip_et']:>9s}{(d['home']+' '+fmt(ln)) if ln is not None else 'none':>12s}{d['home']+' '+fmt(round(-hm, 1)):>12s}{d['pick']:>6s}{d['pick_win_pct']:7.1f}{((d['market_home_win_pct'] if d['pick'] == d['home'] else 100-d['market_home_win_pct']) if ln is not None else 0):7.1f}{((d['control_home_win_pct'] if d['pick'] == d['home'] else 100-d['control_home_win_pct']) if ln is not None else 0):9.1f}  {d['side']+' '+fmt(d['side_line'])+' ('+fmt(d['test_bet_price'])+'), '+str(d['side_cover_pct'])+'% to cover' if d.get('test_bet') == 'yes' else '-'}")
    put(work, 'lock', docs)


def program(): return hashlib.sha256(b''.join(open(os.path.join(model.HERE, f), 'rb').read() for f in ('model.py', 'record.py', 'tuned.py', 'plan.json', 'daily_plan.json', 'tuned_plan.json', 'tables.json', 'state.npz', 'trees.npz', 'luck.npz'))).hexdigest()[:16]


def read_lineups(path, names):
    """First line: the time printed in the league's lineup file. Then four lines a team, names separated by semicolons:
    TEAM | Confirmed        (or TEAM | Expected, and nothing more for that team)
    starters: ...
    active: ...             (active players who do not start)
    inactive: ...
    Also reads one player a line: TEAM | Player | position or - | Confirmed | Active or Inactive."""
    act, st, out, stamp_, missing, exp, cur = {}, {}, {}, '', [], set(), None
    def add(t, who, starts, on):
        w = who.split(); a = names.find(t, w[0], ' '.join(w[1:])) if len(w) > 1 else None
        if not on: out[t].append(who)
        if a is None: missing.append(f'{who} ({AB[t]}, {"Active" if on else "Inactive"})'); return
        if on: act[t].add(a); starts and st[t].add(a)
    for q in open(path, encoding='utf-8'):
        q = q.strip()
        if not q: continue
        lab, _, rest = q.partition(':')
        if lab.strip().lower() in ('starters', 'active', 'inactive'):
            if cur is None: stop(f'no confirmed team above this line: {q[:80]}')
            for who in rest.split(';'):
                if who.strip(): add(cur, who.strip(), lab.strip().lower() == 'starters', lab.strip().lower() != 'inactive')
            continue
        if '|' not in q: stamp_ = q; continue
        c = [v.strip() for v in q.split('|')]; t = team(c[0])
        if t is None or len(c) not in (2, 5): stop(f'row not understood: {q}')
        if not c[-1 if len(c) == 2 else 3].lower().startswith('confirm'): exp.add(t); cur = None; continue
        act.setdefault(t, set()); st.setdefault(t, set()); out.setdefault(t, []); cur = t
        if len(c) == 5: add(t, c[1], c[2] not in ('', '-'), c[4].lower().startswith('active'))
    return stamp_, act, st, out, missing, exp


def lineups(work, wanted):
    B = load(work); day = B['day']; games, ups = saved(work, 'games'), saved(work, 'updates'); names = Names(B['S']); head, act, st, out, missing, exp = read_lineups(os.path.join(work, 'lineups.txt'), names); g = B['games']; at = now(); docs, table = [], []
    t, x = model.with_report(B, {t: None for t in set(g.home)|set(g.away)}); use = []   # the confirmed lists replace the morning report
    for r in t.itertuples():
        tag = f'{AB[r.away]}-{AB[r.home]}'; gid = f'{day}-{tag}'
        if tag not in wanted: continue
        if gid not in games: print(f'SKIPPED {tag}: it has no locked original'); continue
        if gid in ups: print(f'SKIPPED {tag}: its lineup update is already saved'); continue
        if at >= tip_of(r)+dt.timedelta(minutes=9): print(f'SKIPPED {tag}: too late, the game has started'); continue
        if r.home in exp or r.away in exp or r.home not in act or r.away not in act: print(f'NOT CONFIRMED YET {tag}: read the lineup file again in a few minutes'); continue
        if not (len(st[r.home]) == len(st[r.away]) == 5): print(f'  note {tag}: starters matched {len(st[r.away])} away and {len(st[r.home])} home (5 each expected)')
        if min(len(act[r.home]), len(act[r.away])) < 7: print(f'NOT USED {tag}: fewer than 7 active players matched, check the copied rows'); continue
        use.append(r.game_id)
    if missing: print('  no minutes on record this season (no effect):', '; '.join(missing))
    if not use: print('NOTHING TO SAVE'); return
    u, y = model.with_lineups(t, x, B['regulars'], act, st, use)
    for r in u.itertuples():
        gid = f'{day}-{AB[r.away]}-{AB[r.home]}'; o = games[gid][0]; rows = player_rows(y, r); nm = lambda q: ', '.join(names.name[a] for a in sorted(st[q], key=lambda a: names.name[a]))
        d = dict(date=day, game=o['game'], away=o['away'], home=o['home'], espn_id=int(r.game_id), made_at=stamp(at), made_at_utc=utc(at), tip_et=o['tip_et'], lineups_confirmed=head, my_home_margin=r1(r.mine, 2), my_home_win_pct=pct(r.chance), my_home_score=r1(r.home_pts), my_away_score=r1(r.away_pts), morning_home_margin=o['my_home_margin'], morning_home_win_pct=o['my_home_win_pct'], first_home_margin=r1(r.first, 2), first_home_win_pct=pct(r.first_chance), change_points=r1(r.mine-o['my_home_margin'], 2), pick=AB[r.home] if r.chance > .5 else AB[r.away], pick_win_pct=pct(max(r.chance, 1-r.chance)), away_starters=nm(r.away), home_starters=nm(r.home), away_inactive=', '.join(out[r.away]), home_inactive=', '.join(out[r.home]), original_fingerprint=sha(o)[:16], players=len(rows))
        docs += [('updates', gid, d), ('update_players', gid, dict(date=day, game=o['game'], made_at=stamp(at), players=len(rows), rows=json.dumps(rows, ensure_ascii=False, separators=(',', ':'))))]; table.append(d)
    print('LINEUP UPDATE', stamp(at)); [print(f"  {d['game']}: home margin {d['morning_home_margin']:+.1f} this morning, {d['my_home_margin']:+.1f} now ({d['change_points']:+.1f}); {d['pick']} {d['pick_win_pct']:.1f}% to win") for d in table]; put(work, 'lineups_'+at.strftime('%H%M'), docs)


def closing(gid):
    """DraftKings' last line before tip-off, from ESPN's saved game file."""
    u = f'https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-raw/main/nba/json/raw/{gid}.json'
    for k in range(3):
        try: d = json.load(urllib.request.urlopen(u, timeout=60)); break
        except Exception: time.sleep(2*(k+1))
    else: return {}
    p = [x for x in (d.get('pickcenter') or []) if x.get('pointSpread')]
    if not p: return {}
    f = lambda part, side: (((p[0].get(part) or {}).get(side) or {}).get('close') or {}); n = lambda v: None if v is None else num(v); return dict(close_line_home=n(f('pointSpread', 'home').get('line')), close_moneyline_home=n(f('moneyline', 'home').get('odds')), close_moneyline_away=n(f('moneyline', 'away').get('odds')), close_total=n(f('total', 'over').get('line')))


def check_originals(games, players, days, updates=()):
    """Every original and every lineup update must still be version 1, and every day's fingerprint must still match."""
    bad = [f'{c} {i} is at version {v}' for c, D in (('games', games), ('players', players), ('updates', dict(updates))) for i, (_, v) in D.items() if v not in (None, 1)]; prev = 'first day'
    for day in sorted(days):
        d = days[day][0]; body = sorted([('games', i, sha(f)) for i, (f, _) in games.items() if f['date'] == day]+[('players', i, sha(f)) for i, (f, _) in players.items() if f['date'] == day]); fp = sha([d['previous_fingerprint'], body])
        if d['previous_fingerprint'] != prev: bad.append(f'{day}: the chain to the day before is broken')
        if fp != d['fingerprint']: bad.append(f'{day}: fingerprint does not match')
        prev = d['fingerprint']
    return bad


def kind(f):
    return 'weeks' if 'week_of' in f else 'days' if 'weekday' in f else 'games' if 'my_home_margin_before_report' in f else 'updates' if 'lineups_confirmed' in f else 'results' if 'status' in f else 'players' if 'injury_report' in f else 'update_players' if 'made_at' in f else 'result_players' if 'rows' in f else None


def gather(work, paths):
    """Sorts saved db_list files into WORK/record by what is in them."""
    got = {c: {} for c in ('games', 'players', 'updates', 'update_players', 'results', 'days', 'weeks', 'result_players')}; folder = os.path.join(work, 'record'); os.makedirs(folder, exist_ok=True)
    for p in paths:
        for ln in open(p, encoding='utf-8'):
            if ln.strip().startswith('{'):
                d = json.loads(ln)
                if 'id' in d and isinstance(d.get('data'), dict):
                    c = kind(d['data'])
                    if c is None: stop(f"{p}: document {d['id']} does not belong to the record")
                    got[c][d['id']] = dict(id=d['id'], data=d['data'], version=d.get('version'))
    for c, D in got.items():
        with open(os.path.join(folder, c+'.jsonl'), 'w', encoding='utf-8') as f: [f.write(json.dumps(D[i], ensure_ascii=False)+'\n') for i in sorted(D)]
    print('SAVED RECORD', ', '.join(f'{c} {len(D)}' for c, D in got.items() if D) or 'empty'); return verify(work)


def verify(work):
    games, players, days, ups, ups_players = (saved(work, k) for k in ('games', 'players', 'days', 'updates', 'update_players')); bad = check_originals(games, players, days, ups); print(f'ORIGINALS {len(games)} games over {len(days)} days:', 'all untouched, fingerprints match' if not bad else 'PROBLEM: '+'; '.join(bad))
    for i in games:
        if i not in players: print('PROBLEM: no player lines saved for', i)
    for i in ups:
        if i not in ups_players: print('PROBLEM: no player lines saved for the lineup update', i)
    day = now().astimezone(ET).strftime('%Y-%m-%d'); mine = [i for i, (d, _) in games.items() if d['date'] == day]; print('TODAY', day, f"locked at {days[day][0]['locked_at']}, {len(mine)} games" if day in days else 'NOT LOCKED', '| clock', stamp(now()))
    for i in sorted(mine, key=lambda i: games[i][0]['tip_utc']): print(f"  {i[11:]}  {games[i][0]['tip_et']} ET  {'lineup update saved '+ups[i][0]['made_at'] if i in ups else 'no lineup update yet'}")
    return bad


def score(work, folder=None, close=closing, today=None):
    games, players, ups, ups_players, res, days = (saved(work, k) for k in ('games', 'players', 'updates', 'update_players', 'results', 'days')); today = today or now().astimezone(ET).strftime('%Y-%m-%d'); folder = folder or os.path.join(work, 'season'); bad = check_originals(games, players, days, ups); print(f'ORIGINALS {len(games)} games over {len(days)} days:', 'all untouched, fingerprints match' if not bad else 'PROBLEM: '+'; '.join(bad)); todo = sorted(i for i, (d, _) in games.items() if i not in res and d['date'] < today)
    if not todo: print('NOTHING NEW TO SCORE'); return
    s = pd.read_parquet(os.path.join(folder, 'schedule.parquet')).drop_duplicates('game_id').set_index('game_id'); p = pd.read_parquet(os.path.join(folder, 'box.parquet')); P, D = model.plans(); C = P['curves']; docs, table, wait = [], [], []
    for i in todo:
        o = games[i][0]; g = o['espn_id']; q = s.loc[g] if g in s.index else None; b = p[p.game_id == g].drop_duplicates('athlete_id')
        if q is not None and q.status_type_name in ('STATUS_POSTPONED', 'STATUS_CANCELED'): docs.append(('results', i, dict(date=o['date'], game=o['game'], status='postponed'))); continue
        if q is None or not bool(q.status_type_completed) or len(b) == 0: wait.append(o['game']+' '+o['date']); continue
        hs, as_ = int(q.home_score), int(q.away_score); m = hs-as_; y = float(m > 0); fp, fm = o.get('first_home_win_pct', o['my_home_win_pct']), o.get('first_home_margin', o['my_home_margin']); br = lambda v: None if v is None else r1((v/100-y)**2, 5); right = lambda v: None if v is None else int((v > 50) == (y == 1)); c = close(g); cl = c.get('close_line_home'); a, h = implied(c.get('close_moneyline_away')), implied(c.get('close_moneyline_home')); cp = pct(h/(h+a)) if a and h else (pct(chance(-cl, C['close'])) if cl is not None else None); u = ups.get(i, (None,))[0]
        d = dict(date=o['date'], game=o['game'], away=o['away'], home=o['home'], status='final', away_score=as_, home_score=hs, winner=o['home'] if y else o['away'], home_margin=m, **{k: c.get(k) for k in ('close_line_home', 'close_moneyline_home', 'close_moneyline_away', 'close_total')}, close_home_win_pct=cp, my_right=right(o['my_home_win_pct']), book_right=right(o.get('market_home_win_pct')), close_right=right(cp), control_right=right(o.get('control_home_win_pct')), old_rating_right=right(o['old_rating_home_win_pct']), update_right=right(u['my_home_win_pct']) if u else None, first_right=right(fp), version=o.get('version'),
                 brier_mine=br(o['my_home_win_pct']), brier_mine_before_report=br(o['my_home_win_pct_before_report']), brier_book_at_lock=br(o.get('market_home_win_pct')), brier_book_at_close=br(cp), brier_control=br(o.get('control_home_win_pct')), brier_old_rating=br(o['old_rating_home_win_pct']), brier_mix=br(o.get('mix_home_win_pct')), brier_update=br(u['my_home_win_pct']) if u else None, my_margin_miss=r1(abs(m-o['my_home_margin'])), update_margin_miss=r1(abs(m-u['my_home_margin'])) if u else None, brier_first=br(fp), first_margin_miss=r1(abs(m-fm)), brier_update_first=br(u.get('first_home_win_pct', u['my_home_win_pct'])) if u else None)
        lh = o.get('line_home')
        if lh is not None:
            home = o['side'] == o['home']; sgn = 1 if home else -1; z = sgn*(m+lh); d['line_margin_miss'] = r1(abs(m+lh)); d['my_side'] = o['side']; d['my_side_covered'] = None if z == 0 else int(z > 0)
            if cl is not None: d['line_moved_toward_me'] = r1(sgn*(lh-cl))+0.
            if o['test_bet'] == 'yes': pr = o['test_bet_price'] if o['test_bet_price'] is not None else -110.; d['test_bet'] = f"{o['side']} {o['side_line']:+g}"; d['test_bet_result'] = 'push' if z == 0 else 'won' if z > 0 else 'lost'; d['test_bet_profit'] = 0. if z == 0 else round(STAKE*(pr/100 if pr > 0 else 100/-pr), 2) if z > 0 else -float(STAKE)
        real = {int(k): (float(v or 0), int(w or 0), int(e or 0), int(f or 0)) for k, v, w, e, f in zip(b.athlete_id, b.minutes.fillna(0), b.points.fillna(0), b.rebounds.fillna(0), b.assists.fillna(0))}; early = json.loads(players[i][0]['rows']) if i in players else []; d.update(player_scores(early, real, '')); late = json.loads(ups_players[i][0]['rows']) if i in ups_players else []; d.update(player_scores(late, real, 'update_', {r['id'] for r in early if r.get('min', 0) >= 12}) if late else {}); docs += [('results', i, d), ('result_players', i, dict(date=o['date'], game=o['game'], rows=json.dumps([dict(id=k, min=round(v[0]), pts=v[1], reb=v[2], ast=v[3]) for k, v in real.items() if v[0] > 0], separators=(',', ':'))))]; table.append(d)
    f = lambda v: '' if v is None else f'{v:g}'
    for d in table: print(f"  {d['date']} {d['game']}: {d['away']} {d['away_score']}, {d['home']} {d['home_score']} | my pick {'right' if d['my_right'] else 'wrong'} | miss {d['my_margin_miss']} (line {f(d.get('line_margin_miss'))}) | line toward me {f(d.get('line_moved_toward_me'))} | {d.get('test_bet', 'no test bet')} {d.get('test_bet_result', '')} | players: points miss {f(d.get('points_miss'))} of {f(d.get('players_scored'))}, in range {f(d.get('points_in_range'))}")
    if wait: print('WAITING for results:', '; '.join(wait))
    if table: print(summary({d['date']+d['game']: d for d in table}, 'THESE GAMES')[0]); allr = {**{k: v[0] for k, v in res.items()}, **{i: d for c, i, d in docs if c == 'results'}}; print(summary(allr, 'SINCE THE START')[0])
    put(work, 'score', docs)


def player_scores(rows, real, tag, only=None):
    """Players projected for 12 or more minutes who played, plus how often a player's chance to play was right. For lineup updates: the same players as the morning version."""
    z = [(r, real[r['id']]) for r in rows if 'pts' in r and (r['id'] in only if only is not None else r['min'] >= 12) and r['id'] in real and real[r['id']][0] > 0]; n = len(z)
    if not n: return {}
    k = [(r['chance'], float(real.get(r['id'], (0,))[0] > 0)) for r in rows]; av = [(r, v) for r, v in z if r.get('avg') is not None]
    return {tag+'players_scored': n, tag+'minutes_miss': round(sum(abs(r['min']-v[0]) for r, v in z)/n, 2), tag+'points_miss': round(sum(abs(r['pts']-v[1]) for r, v in z)/n, 2), tag+'points_miss_season_average': round(sum(abs(r['avg']-v[1]) for r, v in av)/max(len(av), 1), 2), **({tag+'first_minutes_miss': round(sum(abs(r.get('min1', r['min'])-v[0]) for r, v in z)/n, 2), tag+'first_points_miss': round(sum(abs(r.get('pts1', r['pts'])-v[1]) for r, v in z)/n, 2)} if not tag else {}), tag+'points_in_range': sum(r['lo'] <= v[1] <= r['hi'] for r, v in z), tag+'play_brier': round(sum((c/100-w)**2 for c, w in k)/len(k), 4)}


def summary(R, title, seed=1):
    """Plain totals for a set of results. Returns (text, fields)."""
    z = [d for d in R.values() if d.get('status') == 'final']; n = len(z)
    if not n: return f'{title}: no finished games', dict(games=0)
    F = dict(games=n); col = lambda k: [d[k] for d in z if d.get(k) is not None]; mean = lambda v: float(np.mean(v)) if len(v) else None; T = [f'{title}: {n} games']
    for lab, k in (('my number', 'my_right'), ('first version, unchanged', 'first_right'), ('control', 'control_right'), ('book at the lock', 'book_right'), ('book at the close', 'close_right'), ('after lineups', 'update_right')):
        v = col(k); F[k] = sum(v); F[k+'_of'] = len(v)
        if v: T.append(f'  winners right, {lab}: {sum(v)} of {len(v)} ({100*mean(v):.0f}%)')
    for lab, k in (('my number', 'brier_mine'), ('first version, unchanged', 'brier_first'), ('without the injury report', 'brier_mine_before_report'), ('control', 'brier_control'), ('book at the lock', 'brier_book_at_lock'), ('book at the close', 'brier_book_at_close'), ('mix', 'brier_mix'), ('after lineups', 'brier_update'), ('after lineups, first version', 'brier_update_first')):
        v = col(k); F[k] = r1(mean(v), 4)
        if v: T.append(f'  Brier, {lab}: {mean(v):.4f} ({len(v)} games)')
    u = [d for d in z if d.get('brier_update') is not None]
    if u: F['brier_mine_same_games'] = r1(mean([d['brier_mine'] for d in u]), 4); T.append(f"  Brier, my morning number on the {len(u)} games with lineup updates: {F['brier_mine_same_games']:.4f}")
    v = [d for d in z if d.get('version') and d.get('brier_first') is not None]
    if v: F['since_tuning'], F['brier_mine_since_tuning'], F['brier_first_since_tuning'] = len(v), r1(mean([d['brier_mine'] for d in v]), 4), r1(mean([d['brier_first'] for d in v]), 4); T.append(f"  since the Dec 30 tuning ({len(v)} games): Brier tuned {F['brier_mine_since_tuning']:.4f}, first version {F['brier_first_since_tuning']:.4f}; winners {sum(d['my_right'] for d in v)} and {sum(d['first_right'] for d in v)}; margin miss {mean([d['my_margin_miss'] for d in v]):.2f} and {mean([d['first_margin_miss'] for d in v]):.2f}")
    b = [d for d in z if d.get('brier_book_at_lock') is not None]; days = sorted({d['date'] for d in b})
    if len(days) >= 10: rng = np.random.default_rng(seed); s = np.array([sum(d['brier_mine']-d['brier_book_at_lock'] for d in b if d['date'] == q) for q in days]); c = np.array([sum(d['date'] == q for d in b) for q in days]); w = rng.multinomial(len(days), np.ones(len(days))/len(days), 10000); r = (w@s)/(w@c); F['brier_gap'], F['brier_gap_low'], F['brier_gap_high'] = r1(s.sum()/c.sum(), 4), r1(np.quantile(r, .025), 4), r1(np.quantile(r, .975), 4); T.append(f"  my number minus the book at the lock: {F['brier_gap']:+.4f}, 95% range {F['brier_gap_low']:+.4f} to {F['brier_gap_high']:+.4f} (below zero = I was better)")
    F['my_margin_miss'], F['line_margin_miss'] = r1(mean(col('my_margin_miss')), 2), r1(mean(col('line_margin_miss')), 2); T.append(f"  typical miss on the margin: mine {F['my_margin_miss']}, the line {F['line_margin_miss']}"); mv = [d for d in z if d.get('line_moved_toward_me') is not None]; F['moved_toward_me'], F['moved_away'], F['average_move'] = sum(d['line_moved_toward_me'] > 0 for d in mv), sum(d['line_moved_toward_me'] < 0 for d in mv), r1(mean([d['line_moved_toward_me'] for d in mv]), 2)
    if mv: T.append(f"  line from the lock to the close: toward my side {F['moved_toward_me']}, away {F['moved_away']}, same {len(mv)-F['moved_toward_me']-F['moved_away']}, average {F['average_move']:+.2f} points")
    t = [d for d in z if d.get('test_bet_result')]; W, Lo, Pu = (sum(d['test_bet_result'] == k for d in t) for k in ('won', 'lost', 'push')); F.update(bets=len(t), bets_won=W, bets_lost=Lo, bets_push=Pu, profit=round(sum(d['test_bet_profit'] for d in t), 2)); bm = [d['line_moved_toward_me'] for d in t if d.get('line_moved_toward_me') is not None]; F['bets_moved_toward_me'], F['bets_moved_away'] = sum(v > 0 for v in bm), sum(v < 0 for v in bm)
    T.append(f"  pretend $100 bets: {W} won, {Lo} lost{f', {Pu} push' if Pu else ''}, {'+' if F['profit'] >= 0 else '-'}${abs(F['profit']):,.0f} pretend" if t else '  no pretend bets')
    dog = lambda d: ' +' in str(d.get('test_bet')); side = lambda q: (sum(d['test_bet_result'] == 'won' for d in q), sum(d['test_bet_result'] == 'lost' for d in q)); F['underdog_won'], F['underdog_lost'] = side([d for d in t if dog(d)]); F['favorite_won'], F['favorite_lost'] = side([d for d in t if not dog(d)])
    if t: T.append(f"  those bets by side: underdogs {F['underdog_won']}-{F['underdog_lost']}, favorites {F['favorite_won']}-{F['favorite_lost']}")
    k = [d for d in z if d.get('players_scored')]
    if k:
        q = lambda c, r='': sum(d[r+c]*d[r+'players_scored'] for d in k if d.get(r+'players_scored'))/sum(d[r+'players_scored'] for d in k if d.get(r+'players_scored')); F.update(players=sum(d['players_scored'] for d in k), minutes_miss=r1(q('minutes_miss'), 2), points_miss=r1(q('points_miss'), 2), points_miss_season_average=r1(q('points_miss_season_average'), 2), in_range_pct=r1(100*sum(d['points_in_range'] for d in k)/sum(d['players_scored'] for d in k))); T.append(f"  players ({F['players']}): points miss {F['points_miss']} (season average would miss {F['points_miss_season_average']}), minutes miss {F['minutes_miss']}, inside my 80% range {F['in_range_pct']}%")
        w = [d for d in k if d.get('version') and d.get('first_points_miss') is not None]
        if w: q2 = lambda c: sum(d[c]*d['players_scored'] for d in w)/sum(d['players_scored'] for d in w); F.update(first_points_miss=r1(q2('first_points_miss'), 2), first_minutes_miss=r1(q2('first_minutes_miss'), 2)); T.append(f"  same players since the tuning: points miss {q2('points_miss'):.2f} tuned, {q2('first_points_miss'):.2f} first version; minutes miss {q2('minutes_miss'):.2f} and {q2('first_minutes_miss'):.2f}")
        if any(d.get('update_players_scored') for d in k): F.update(update_points_miss=r1(q('points_miss', 'update_'), 2), update_minutes_miss=r1(q('minutes_miss', 'update_'), 2)); T.append(f"  players after lineups: points miss {F['update_points_miss']}, minutes miss {F['update_minutes_miss']}")
    return '\n'.join(T), F


def week(work, today=None):
    res, weeks, games = saved(work, 'results'), saved(work, 'weeks'), saved(work, 'games'); d = pd.Timestamp(today or now().astimezone(ET).strftime('%Y-%m-%d')); mon = d-pd.Timedelta(days=d.weekday()+7); sun = mon+pd.Timedelta(days=6); wid = str(mon.date())
    for p in sorted(glob.glob(os.path.join(work, 'out', 'score', 'results__*.json'))): res.setdefault(os.path.basename(p)[9:-5], (json.load(open(p, encoding='utf-8')), 1))
    if wid in weeks: print('WEEK ALREADY REPORTED', wid); return
    R = {k: v[0] for k, v in res.items()}; W = {k: v for k, v in R.items() if wid <= v['date'] <= str(sun.date())}; open_ = [k for k, v in games.items() if wid <= v[0]['date'] <= str(sun.date()) and k not in R]
    if not W: print('NO FINISHED GAMES that week', wid); return
    if open_: print(f'NOT YET: {len(open_)} games of that week have no result:', ', '.join(open_)); return
    tw, fw = summary(W, f'WEEK {mon.strftime("%b %-d")} to {sun.strftime("%b %-d, %Y")}'); ta, fa = summary(R, 'SINCE THE START'); print(tw); print(ta); z = [v for v in W.values() if v.get('status') == 'final']; best, worst = min(z, key=lambda v: v['my_margin_miss']), max(z, key=lambda v: v['my_margin_miss'])
    put(work, 'week', [('weeks', wid, dict(week_of=wid, from_date=wid, to_date=str(sun.date()), made_at=stamp(now()), **fw, closest_game=f"{best['game']} {best['date']}", closest_miss=best['my_margin_miss'], worst_game=f"{worst['game']} {worst['date']}", worst_miss=worst['my_margin_miss'], since_start=json.dumps(fa, separators=(',', ':'))))])


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) < 2 or a[0] not in ('start', 'gather', 'lock', 'lineups', 'score', 'week'): print(__doc__); sys.exit(2)
    {'start': lambda: start(a[1]), 'lock': lambda: lock(a[1]), 'gather': lambda: gather(a[1], a[2:]), 'lineups': lambda: lineups(a[1], a[2:]), 'score': lambda: score(a[1]), 'week': lambda: week(a[1])}[a[0]]()
