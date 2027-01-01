"""What is known right now, read at the source, no browser: the league's own injury report (a new PDF every 15 minutes), the league's lineup file, and the
DraftKings prices ESPN keeps for each game.

python3 league.py ENGINE WORK                      injuries and lines: WORK/report.txt, WORK/sources.txt, WORK/lines.txt
python3 league.py ENGINE WORK --lineups A-B C-D     confirmed lineups for those games: WORK/lineups.txt
python3 league.py ENGINE WORK --trail lock          after a forecast is made: one document with every read behind it, for the record page
All three are in the formats record.py and sheet.py read, and need WORK/built.pkl. Every read is logged in WORK/reads.json: what, when it was published, when it was
read, and the fingerprint of the file.
Exit 0: all read. 3: no injury report (nothing written for injuries). 4: injuries read, no lines. 5: the lineup file could not be read. 6: read, but not every game asked for is confirmed yet.
Reads only, and makes no forecast."""
import sys, os, re, json, argparse, hashlib, subprocess, datetime as dt
REPORTS = 'https://ak-static.cms.nba.com/referee/injury/Injury-Report_{}.pdf'; ODDS = 'https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events/{0}/competitions/{0}/odds?limit=50'; ODDS2 = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={0}'; LINEUPS = 'https://stats.nba.com/js/data/leaders/00_daily_lineups_{}.json'
WORDS = ('Out', 'Doubtful', 'Questionable', 'Probable', 'Available'); DATE, TIME, GAME = re.compile(r'^\d\d/\d\d/\d{4}$'), re.compile(r'^\d\d:\d\d \(ET\)$'), re.compile(r'^([A-Z]{2,3})@([A-Z]{2,3})$'); GLUED = re.compile(r'^(.*,.*\S)\s('+'|'.join(WORDS)+')$'); HEAD = re.compile(r'Injury\s+Report:\s*(\d\d/\d\d/\d\d)\s+(\d\d:\d\d)\s+([AP]M)')


def fetch(url, path=None):
    c = subprocess.run(['curl', '-s', '-f', '--max-time', '30', url]+(['-o', path] if path else []), capture_output=True); return c.stdout if c.returncode == 0 else None


def log(work, **k):
    """One line of the paper trail: what was read, when it says it was published, when it was read, and its fingerprint."""
    p = os.path.join(work, 'reads.json'); old = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else []; old.append(k); json.dump(old, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)


def text(pdf):
    try: return subprocess.run(['pdftotext', '-layout', pdf, '-'], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError): pass
    import pdfplumber                                     # backup reader: words by position, wide gaps kept as column breaks
    out = []
    with pdfplumber.open(pdf) as p:
        for q in p.pages:
            rows_, last = [], None
            for w in sorted(q.extract_words(x_tolerance=1, y_tolerance=2), key=lambda w: (w['top'], w['x0'])):
                if last is None or w['top']-last > 2.5: rows_.append([]); last = w['top']
                rows_[-1].append(w)
            for r in rows_:
                r.sort(key=lambda w: w['x0']); z = r[0]['text']
                for u, v in zip(r, r[1:]): z += ('   ' if v['x0']-u['x1'] > 5 else ' ')+v['text']
                out.append(z)
    return '\n'.join(out)


def rows(s, team):
    """-> stamp, [(date, team id, 'Last, First' or None, status word or None)], matchups by date, lines that could not be read"""
    m = HEAD.search(s); day = tm = None; out, games, odd = [], set(), []
    for ln in s.splitlines():
        t = [v for v in re.split(r'\s{2,}', ln.strip()) if v]; k = 0
        if not t or t[0] == 'Injury' or t[0].startswith(('Injury Report:', 'Game Date', 'Page ')): continue
        if DATE.match(t[k]): day = t[k]; k += 1
        if k < len(t) and TIME.match(t[k]): k += 1
        if k < len(t) and GAME.match(t[k]): a, h = GAME.match(t[k]).groups(); games.add((day, team(a), team(h))); tm = None; k += 1
        if k < len(t) and team(t[k]) is not None: tm = team(t[k]); k += 1
        z = t[k:]
        if z and 'NOT YET SUBMITTED' in z[0]: out.append((day, tm, None, None)); continue
        if len(z) >= 2 and z[1] in WORDS and ',' in z[0]: out.append((day, tm, z[0], z[1])); continue
        if z and GLUED.match(z[0]): q = GLUED.match(z[0]); out.append((day, tm, q[1], q[2])); continue
        if any(v in WORDS for v in z): odd.append(ln.strip()[:100])
    return (f'{m[1]} {m[2]} {m[3]}' if m else None), out, games, odd


def report(work, B, R, stamp=None):
    now = R.now().astimezone(R.ET); day = B['day']; t = now.replace(second=0, microsecond=0, minute=now.minute//15*15); pdf = os.path.join(work, 'league.pdf'); want = dt.date.fromisoformat(day)
    for k in range(1 if stamp else 60):
        n = stamp or (t-dt.timedelta(minutes=15*k)).strftime('%Y-%m-%d_%I_%M%p')
        if not n.startswith(day): break
        if fetch(REPORTS.format(n), pdf) is None: continue
        head, got, games, odd = rows(text(pdf), R.team)
        if head is None or not head.startswith(want.strftime('%m/%d/%y')) or not got: print('this report could not be read:', n); continue
        d = want.strftime('%m/%d/%Y'); full = {q: v[2] for q, v in R.TEAMS.items()}; out = [head]; quiet = []; g = B['games']
        for r in g.itertuples():
            on = (d, r.away, r.home) in games
            for q in (r.away, r.home):
                z = [(w, s) for dd, tt, w, s in got if dd == d and tt == q]; who = [f'{w} {s}' for w, s in z if w]
                if not on and not z: quiet.append(R.NICK[q]); out.append(f'{d} | {R.TEAMS[q][1]} | NOT YET SUBMITTED'); print('not on the report at all, treated as not filed yet:', full[q]); continue
                if z and not who: quiet.append(R.NICK[q])
                out.append(f'{d} | {R.TEAMS[q][1]} | '+('; '.join(who) if who else 'NOT YET SUBMITTED' if z else 'NONE LISTED'))
        got_at = R.now(); log(work, what='injury report', url=REPORTS.format(n), published=dt.datetime.strptime(head, '%m/%d/%y %I:%M %p').replace(tzinfo=R.ET).astimezone(dt.timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z'), read_utc=R.utc(got_at), sha256=hashlib.sha256(open(pdf, 'rb').read()).hexdigest(), not_filed=quiet)
        at = head.split(' ', 1)[1].lstrip('0'); open(os.path.join(work, 'report.txt'), 'w', encoding='utf-8').write('\n'.join(out)+'\n'); open(os.path.join(work, 'sources.txt'), 'w', encoding='utf-8').write(f"the league's injury report, {at} ET\n")
        print(f"INJURIES: the league's report of {at} ET, {sum(1 for x in got if x[0] == d and x[2])} players on today's teams | not filed yet: {', '.join(quiet) or 'nobody'}"+(f' | {len(odd)} lines not understood: {odd[:3]}' if odd else '')); return True
    print('NO INJURY REPORT could be read from the league'); return False


def prices(gid):
    """DraftKings' prices for one game, as ESPN keeps them, and the bytes they came from. ESPN has them at two addresses. The second is a backup. Both can be empty for a while: on Jan 1, 2027 they were from about 3:46 to 3:58 AM.
    Returns (prices, bytes, address). prices is None when neither has any, and address is then None if neither could be read."""
    dk = lambda l: next((v for v in l or [] if v.get('provider', {}).get('name') == 'DraftKings'), None); got = None
    for url, key in ((ODDS, 'items'), (ODDS2, 'pickcenter')):
        raw = fetch(url.format(gid))
        try: q = dk(json.loads(raw).get(key)) if raw else None
        except (ValueError, AttributeError): continue
        if raw: got = url
        if q is None: continue
        if key == 'items': return q, raw, url
        w = lambda v, f='+g': None if v is None else dict(american=format(v, f)); s = q.get('spread'); side = lambda o, sp: dict(current=dict(pointSpread=w(sp), spread=w((o or {}).get('spreadOdds')), moneyLine=w((o or {}).get('moneyLine'))))   # put in the first address's shape
        return dict(homeTeamOdds=side(q.get('homeTeamOdds'), s), awayTeamOdds=side(q.get('awayTeamOdds'), None if s is None else -s), current=dict(total=w(q.get('overUnder'), 'g'), over=w(q.get('overOdds')), under=w(q.get('underOdds')))), raw, url
    return None, b'', got


def lines(work, B, R):
    now = R.now(); out = [f'read at {R.clock(now)} ET']; trail = {}; am = lambda o, k: (((o or {}).get('current') or {}).get(k) or {}).get('american'); n = backup = 0
    for r in B['games'].itertuples():
        if R.tip_of(r) <= now: continue
        q, raw, url = prices(r.game_id); got_at = R.now()
        if q is None: print('no DraftKings line yet:' if url else 'DraftKings prices could not be read:', R.NICK[r.away], 'at', R.NICK[r.home]); continue
        a, h, t = q.get('awayTeamOdds'), q.get('homeTeamOdds'), q; z = [(R.TEAMS[r.away][2], a, 'over'), (R.TEAMS[r.home][2], h, 'under')]; k = len(out)
        for name, o, side in z:
            if am(o, 'pointSpread') and am(o, 'spread'): out.append(f"{name}, Spread, {am(o, 'pointSpread')}, {am(o, 'spread')}")
            if am(t, 'total') and am(t, side): out.append(f"Total, {side}, {am(t, 'total')}, {am(t, side)}")
            if am(o, 'moneyLine'): out.append(f"{name}, Moneyline, {am(o, 'moneyLine')}")
        n += len(out) > k; backup += url == ODDS2; trail[f'{R.AB[r.away]}-{R.AB[r.home]}'] = dict(read_utc=R.utc(got_at), sha256=hashlib.sha256(raw).hexdigest(), spread_home=am(h, 'pointSpread'), price_home=am(h, 'spread'), price_away=am(a, 'spread'), win_home=am(h, 'moneyLine'), win_away=am(a, 'moneyLine'), total=am(t, 'total'))
    if not n: print('NO LINES could be read'); return False
    log(work, what='DraftKings prices, as ESPN keeps them', url=ODDS.format('GAME'), published='ESPN gives no time for these', read_utc=R.utc(now), games=trail)
    open(os.path.join(work, 'lines.txt'), 'w', encoding='utf-8').write('\n'.join(out)+'\n'); print(f'LINES: DraftKings, {n} games, {out[0]}'+(f', {backup} from the second address' if backup else '')); return True


def ruled_out(work, B, R):
    """Everyone the league's newest injury report rules out today -> {(team id, name key)}, or None when no report could be read."""
    now = R.now().astimezone(R.ET); day = B['day']; t = now.replace(second=0, microsecond=0, minute=now.minute//15*15); pdf = os.path.join(work, 'league_now.pdf'); want = dt.date.fromisoformat(day)
    for k in range(16):
        n = (t-dt.timedelta(minutes=15*k)).strftime('%Y-%m-%d_%I_%M%p')
        if not n.startswith(day): break
        if fetch(REPORTS.format(n), pdf) is None: continue
        head, got, _, _ = rows(text(pdf), R.team)
        if head is None or not head.startswith(want.strftime('%m/%d/%y')) or not got: continue
        log(work, what='injury report, for players ruled out', url=REPORTS.format(n), published=dt.datetime.strptime(head, '%m/%d/%y %I:%M %p').replace(tzinfo=R.ET).astimezone(dt.timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z'), read_utc=R.utc(R.now()), sha256=hashlib.sha256(open(pdf, 'rb').read()).hexdigest())
        return {(q, R.key(' '.join(v.strip() for v in reversed(w.split(',', 1))))) for d, q, w, st in got if d == want.strftime('%m/%d/%Y') and w and st == 'Out'}
    print('no injury report could be read, so the lineup file stands alone'); return None


def lineups(work, B, R, want):
    """WORK/lineups.txt for the games asked for. A team still shown as Expected gets one line saying so.
    The league's file calls some players Active whom its own injury report has ruled Out. They go under inactive here: of 223 such players in 475 games this season, none played.
    A confirmed starter always stays, because the lineup file is the newer of the two."""
    day = B['day']; url = LINEUPS.format(day.replace('-', '')); raw = fetch(url); at = R.now()
    try: d = json.loads(raw or b''); d['games'][0]['homeTeam']['players']
    except (ValueError, KeyError, IndexError, TypeError): print('NO LINEUP FILE could be read'); return None
    found = {}
    for g in d['games']:
        a, h = g['awayTeam'], g['homeTeam']; ta, th = R.team(a.get('teamAbbreviation')), R.team(h.get('teamAbbreviation'))
        if ta is not None and th is not None: found[f'{R.AB[ta]}-{R.AB[th]}'] = [(ta, a['players']), (th, h['players'])]
    out, stamps, open_, gone, moved = [], [], [], None, []
    for tag in want:
        if tag not in found: print('not in the lineup file:', tag); open_.append(tag); continue
        for t, P in found[tag]:
            sure = len(P) > 0 and all(p.get('lineupStatus') == 'Confirmed' for p in P); act = [p for p in P if p.get('rosterStatus') == 'Active']; st = [p for p in act if (p.get('position') or '').strip()]
            if not sure or len(st) != 5 or len(act) < 7: out.append(f'{R.AB[t]} | Expected'); open_.append(tag); continue
            if gone is None: gone = ruled_out(work, B, R) or set()
            sit = [p for p in act if p not in st and (t, R.key(p['playerName'])) in gone]; moved += [f"{p['playerName'].strip()} ({R.AB[t]})" for p in sit]; act = [p for p in act if p not in sit]
            n = lambda z: '; '.join(p['playerName'].strip() for p in z); out += [f'{R.AB[t]} | Confirmed', 'starters: '+n(st), 'active: '+n([p for p in act if p not in st]), 'inactive: '+n([p for p in P if p.get('rosterStatus') != 'Active']+sit)]; stamps += [p['timestamp'] for p in P if p.get('timestamp')]
    head = max(stamps) if stamps else at.astimezone(R.ET).strftime('%Y-%m-%dT%H:%M:%S'); open(os.path.join(work, 'lineups.txt'), 'w', encoding='utf-8').write('\n'.join([head]+out)+'\n'); log(work, what='lineups', games=list(want), url=url, published=max(stamps)+' Eastern' if stamps else 'not confirmed yet', read_utc=R.utc(at), sha256=hashlib.sha256(raw).hexdigest(), confirmed=[w for w in want if w not in open_])
    if moved: print('ruled out on the injury report, so not counted as playing:', '; '.join(moved))
    print(f"LINEUPS: the league's file, {'stamped '+head if stamps else 'nothing confirmed'}, read {R.clock(at)} ET | confirmed {' '.join(w for w in want if w not in open_) or 'none'} | not yet {' '.join(dict.fromkeys(open_)) or 'none'}"); return not open_


def trail(work, B, R, step):
    """One document for the record: every read behind a forecast. Goes beside the forecast and changes nothing in it."""
    p = os.path.join(work, 'reads.json')
    if not os.path.exists(p): print('nothing was read directly, so there is no paper trail to save'); return
    now = R.now(); i = f"{B['day']}-{step}"; f = os.path.abspath(os.path.join(work, 'out', f'sources__{i}.json')); os.makedirs(os.path.dirname(f), exist_ok=True); made = sorted(q for d, _, fs in os.walk(os.path.join(work, 'out')) for q in (os.path.join(d, x) for x in fs) if os.path.basename(q).startswith(('games__', 'updates__'))); told = os.path.join(work, 'told.json'); old = json.load(open(told)) if os.path.exists(told) else []; made = [q for q in made if q not in old]
    if not made: print('no new forecast since the last paper trail, so there is nothing to save'); return
    doc = dict(date=B['day'], step=step, written_utc=R.utc(now), data_through=B['through'], numbers_built_utc=B.get('built_at'), reads=json.load(open(p, encoding='utf-8')), forecasts=[dict(id=os.path.basename(q)[:-5].split('__', 1)[1], made_utc=(lambda d: d.get('locked_at_utc') or d.get('made_at_utc'))(json.load(open(q, encoding='utf-8'))), sha256=hashlib.sha256(open(q, 'rb').read()).hexdigest()) for q in made])
    json.dump(doc, open(f, 'w', encoding='utf-8'), ensure_ascii=False, indent=0); os.remove(p); json.dump(old+made, open(told, 'w')); print(f'\nSAVE CALL (db_write_files, files =)\n'+json.dumps([dict(op='set', path=f'data/record/sources/{i}', file_path=f)], separators=(',', ':')))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('engine'); ap.add_argument('work'); ap.add_argument('--stamp'); ap.add_argument('--lineups', nargs='+'); ap.add_argument('--trail'); a = ap.parse_args(); sys.path.insert(0, a.engine); import record as R
    B = R.load(a.work)
    if B['games'] is None: print('no games today'); sys.exit(0)
    if a.trail: trail(a.work, B, R, a.trail); sys.exit(0)
    if a.lineups: ok = lineups(a.work, B, R, a.lineups); sys.exit(5 if ok is None else 0 if ok else 6)
    ok = report(a.work, B, R, a.stamp); ln = lines(a.work, B, R); sys.exit(3 if not ok else 0 if ln else 4)
