"""A live read of today's NBA games, using only what held up on past games. Built Dec 30, 2026. Changes no forecast.

python3 liveread.py FILE FILE [HOU-GS ...]      FILE: what db_get or db_list saved for today's documents in the sheet page's collections "sheets" and "trial"

For each game under way it prints the live win chance, the likely final margin and total, where each main player is headed, and then what explains the score so far.

Tested on 15,033 games since Oct 2012, learned up to Apr 2023, judged on the 3,561 since:
- The win chance and the final margin need three things: the lead, the clock and the pregame margin. At halftime a point of pregame margin counts as much as a point on the board.
  On 900 of the newer games this was closer than ESPN's live chance at halftime (Brier .1512 against .1564) and level with it after three quarters and with 6:40 left.
- Leads shrink. About a quarter of a halftime lead goes back, 17% of a lead after three quarters, 13% with 6:40 left.
- None of these changed what came next, alone or together: hot or cold shooting from anywhere, a star's plus-minus tonight, a run over the last 4 or 12 minutes, a big lead blown or erased,
  fouls on the best three players, offensive rebounds, second-chance points, turnovers. They explain the score. They don't say what comes next.
- Players: what is left of my number, almost nothing for being hot or cold (about 1 point for every 13 over or under his pace at halftime), and the size of the lead. In a close game the
  stars stay in: with 6 minutes left a player I had at 20 or more scores about 4.5 more in a game within 9 points, 2.5 with a lead of 15 to 19 and under 1 with a lead of 20.
  Judged on 43,518 player games since Oct 2023. A fast or slow half says next to nothing about the total in the second half.
Pretend money only. Not betting advice."""
import sys, json, math, subprocess, os
K = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'live_formula.json')))
poly = lambda c, x: sum(v*x**(len(c)-1-i) for i, v in enumerate(c)); cap = lambda x: min(max(x, .02), .995)
P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'live_players.json')))['rows']; P = [[0, 0., 1., 0., 0., 0., 0.]]+P+[[48, 0., P[-1][2], 0.]+P[-1][4:]]      # by minutes played: constant, share of what is left of my number, share of points over his pace, extra for a lead of 10 to 14, 15 to 19, 20 or more


def chance(m, lead, x): x = cap(x); return 1/(1+math.exp(-(poly(K['b1'], x)*math.sqrt(1-x)*m+poly(K['b2'], x)/math.sqrt(1-x)*lead)))      # home team, from its pregame margin, its lead and the share of 48 minutes played


def margin(m, lead, x): x = cap(x); return lead+poly(K['c1'], x)*(1-x)*m+poly(K['c2'], x)*math.sqrt(1-x)*lead


def finish(proj, sofar, x, lead):
    """Where a player should end up. A close game keeps the stars on the floor and a lopsided one sits them down."""
    t = 48*min(max(x, 0.), 1.); i = next(i for i in range(len(P)-1) if P[i][0] <= t <= P[i+1][0]); w = (t-P[i][0])/(P[i+1][0]-P[i][0]); c, k, g, *d = ((1-w)*u+w*v for u, v in zip(P[i][1:], P[i+1][1:])); L = abs(lead)
    return sofar+max(0., c+(k+(d[2] if L >= 20 else d[1] if L >= 15 else d[0] if L >= 10 else 0.))*proj*(1-x)+g*(sofar-proj*x))


def read(g, players):
    raw = subprocess.run(['curl', '-s', '--max-time', '30', f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={g['gid']}"], capture_output=True).stdout
    try: d = json.loads(raw); c = d['header']['competitions'][0]; st = c['status']['type']
    except (ValueError, KeyError, IndexError): print(f"\n{g['id']}: could not be read"); return
    if st.get('state') == 'pre': print(f"\n{g['id']}: not started"); return
    T = {t['homeAway']: t for t in c['competitors']}; H, A = int(T['home']['score']), int(T['away']['score']); hn, an = T['home']['team']['name'], T['away']['team']['name']; lead = H-A; m = g['home_by']; by = lambda v: 'about even' if abs(v) < 1 else f"{hn if v > 0 else an} by {abs(v):.0f}"; q = c['status'].get('period') or 1; x = 1.
    if st.get('completed'): print(f"\n{an} {A}, {hn} {H}. {st.get('detail', 'Final')}. My pregame number: {hn if m > 0 else an} by {abs(m):g}, total {g['total']:g}")
    else:
        ck = str(c['status'].get('displayClock') or '0:00').split(':'); left = (int(ck[0])*60+float(ck[1])) if len(ck) == 2 else float(ck[0]); left = 0. if 'Half' in st.get('detail', '') or 'End' in st.get('detail', '') else left; x = min(1., ((q-1)*720+720-left)/2880); e = (d.get('winprobability') or [{}])[-1].get('homeWinPercentage'); print(f"\n{an} {A} at {hn} {H}, {st.get('detail')}")
        if q > 4: print('   overtime: this was only tested on the 48 minutes')
        else:
            p = chance(m, lead, x); s, o, home = (hn, p, True) if p >= .5 else (an, 1-p, False); print(f"   win chance: {s} {o:.0%}, {g['home_chance'] if home else 100-g['home_chance']:.0f}% before the game"+(f", ESPN says {e if home else 1-e:.0%}" if e is not None else '')+f" | likely final margin: {by(margin(m, lead, x))} | likely total: {H+A+g['total']*(1-x):.0f}, my pregame total {g['total']:.0f}")
    me = {r['a']: r for r in players if r['gid'] == g['gid']}; out = []
    for t in d['boxscore'].get('players', []):
        z = t['statistics'][0]; k = {n: i for i, n in enumerate(z['names'])}
        for a in z['athletes']:
            r = me.get(int(a['athlete']['id']))
            if r and a.get('stats'): v = a['stats']; s, f = int(v[k['PTS']]), int(v[k['PF']]); out.append((r['pts'], r['name'], s, s if f >= 6 else finish(r['pts'], s, x, lead), f, v[k['MIN']]))
    out.sort(key=lambda r: -r[0]); print('   '+('final, my number: ' if x == 1 and st.get('completed') else 'now, headed for, my number: ')+'; '.join(f"{n} {s}, "+('' if st.get('completed') else f'{f:.0f}, ')+f"{p:.0f}"+(f" ({pf} fouls)" if pf >= 4 else '') for p, n, s, f, pf, _ in out[:14])); print('   what explains the score (not what comes next):')
    for t in d['boxscore']['teams']: v = {s['name']: s['displayValue'] for s in t['statistics']}; print(f"      {t['team']['name']}: shots {v.get('fieldGoalsMade-fieldGoalsAttempted')}, threes {v.get('threePointFieldGoalsMade-threePointFieldGoalsAttempted')}, free throws {v.get('freeThrowsMade-freeThrowsAttempted')}, offensive rebounds {v.get('offensiveRebounds')}, turnovers {v.get('totalTurnovers', v.get('turnovers'))}, in the paint {v.get('pointsInPaint')}")


def docs(path):
    s = open(path, encoding='utf-8').read(); out = []
    for q in ([s] if s.lstrip().startswith('{') and '\n{' not in s.strip() else s.splitlines()):
        try: d = json.loads(q)
        except ValueError: continue
        if isinstance(d, dict): d = d.get('data', d); out.append(d) if isinstance(d, dict) and 'date' in d else None
    return out


if __name__ == '__main__':
    files = [a for a in sys.argv[1:] if os.path.exists(a)]; want = [a for a in sys.argv[1:] if not os.path.exists(a)]; D = [d for f in files for d in docs(f)]; S = [d for d in D if d.get('games')]; T = [d for d in D if d.get('players') and not d.get('games')]
    if not S: sys.exit('no sheet document found in the files')
    s = max(S, key=lambda d: d['date']); t = next((d for d in T if d['date'] == s['date']), {'players': []}); gid = {q['game']: q['gid'] for q in t['players']}; print(f"{s['date']}, my numbers from {s.get('made_text', '?')} ET")
    for g in s['games']:
        if g['id'] in gid and (not want or g['id'] in want): h = g['pick'] == g['home']; read(dict(id=g['id'], gid=gid[g['id']], home_by=g['by'] if h else -g['by'], home_chance=g['chance'] if h else 100-g['chance'], total=g['total']), t['players'])
