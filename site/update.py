"""Refreshes the forecasts and builds the public page. GitHub runs it from 10 AM to 11 PM Eastern (.github/workflows/daily.yml).

python3 site/update.py due      is a refresh worth it now? Prints go=yes or go=no and changes nothing
python3 site/update.py next     how long to stay on for the next refresh. Prints wait=SECONDS, or wait= when nothing is close. Changes nothing
python3 site/update.py          read the news, score, lock, forecast, then build the page into _site
python3 site/update.py build    only rebuild the page from what's already saved

It only runs the programs in this repo and files what they print. A locked forecast, a result and a Kentucky call are written once and never replaced.
If a source can't be read, the last good sheet stays up."""
import datetime as dt, json, os, re, shutil, subprocess, sys, time
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
WORK, OUT, ET, LAST_NIGHT = 'work', '_site', ZoneInfo('America/New_York'), '2027-04-12'   # the regular season is scored for the last time that morning
LOOKS, LONGEST = ((50, 40), (20, 12)), 120   # every start gets a refresh in its last 50 minutes (aim for 40) and another in its last 20 (aim for 12); a run stays on at most 120 minutes for the next one
REPLACE = {'sheets': 'sheet-data/sheets', 'trial': 'sheet-data/trial', 'uk': 'sheet-data/kentucky'}   # the newest one of the day counts
ONCE = {'trial_results': 'sheet-data/trial_results', 'uk_said': 'sheet-data/kentucky_calls'}          # written once, like everything in record/
RECORD = ('games', 'players', 'days', 'updates', 'update_players', 'results', 'result_players', 'weeks')
problems = []


def read(name):
    p = name+'.jsonl'
    return {d['id']: d for d in map(json.loads, open(p, encoding='utf-8'))} if os.path.exists(p) else {}


def save(path, file):
    """path is the name a program printed, like sheets/2027-01-05 or data/record/games/2027-01-05-NY-PHX."""
    c, i = path.split('/')[-2:]; once = path.startswith('data/record/') or c in ONCE; name = 'record/'+c if path.startswith('data/record/') else ONCE.get(c) or REPLACE[c]; have = read(name)
    if once and i in have: return
    have[i] = dict(id=i, data=json.load(open(file, encoding='utf-8')))
    if path.startswith('data/record/'): have[i]['version'] = 1
    with open(name+'.jsonl', 'w', encoding='utf-8') as f: f.writelines(json.dumps(have[k], ensure_ascii=False)+'\n' for k in sorted(have))


def run(*cmd):
    p = subprocess.run([sys.executable, *cmd], capture_output=True, text=True); print('$', *cmd, f'-> {p.returncode}\n{p.stdout[-3000:]}{p.stderr[-1500:]}', flush=True); return p.returncode, p.stdout


def file_all(text):
    for ln in text.splitlines():
        if ln.startswith('[{'): [save(d['path'], d['file_path']) for d in json.loads(ln)]


def gather():
    code, said = run('engine/record.py', 'gather', WORK, *[f'record/{c}.jsonl' for c in RECORD if os.path.exists(f'record/{c}.jsonl')])
    if code or 'fingerprints match' not in said or 'PROBLEM' in said: raise RuntimeError('the saved record did not pass its check, so nothing was added to it')


def step(*cmd):
    code, said = run(*cmd)
    if code: raise RuntimeError(f'{cmd[0]} stopped')
    return said


def nba(now):
    said = step('engine/record.py', 'start', WORK); gather(); file_all(step('engine/record.py', 'score', WORK)); gather(); file_all(step('engine/record.py', 'week', WORK))
    file_all(step('sheet/trial.py', 'score', 'engine', WORK, WORK+'/trial_scores', *[f for f in ('sheet-data/trial.jsonl', 'sheet-data/trial_results.jsonl') if os.path.exists(f)]))
    if f'{now:%Y-%m-%d}' >= LAST_NIGHT: return
    if 'NO GAMES TODAY' not in said:
        code, _ = run('reader/league.py', 'engine', WORK)
        if code: time.sleep(90); code, _ = run('reader/league.py', 'engine', WORK)
        if code == 3 or not os.path.exists(WORK+'/report.txt'): raise RuntimeError("the league's injury report couldn't be read")
        if 10 <= now.hour < 15: file_all(step('engine/record.py', 'lock', WORK))   # the program itself skips a game that has started and a day that is already locked
    gather(); day = f'{now:%Y-%m-%d}'
    step('sheet/sheet.py', 'engine', WORK, WORK+'/sheet.json', '--results', 'record/results.jsonl', '--morning', 'record/games.jsonl', '--prior', 'sheet-data/sheets.jsonl'); save('sheets/'+day, WORK+'/sheet.json')
    if 'NO GAMES TODAY' not in said: step('sheet/trial.py', 'run', 'engine', WORK, WORK+'/trial.json', '--prior', 'sheet-data/trial.jsonl'); save('trial/'+day, WORK+'/trial.json')


def kentucky():
    cmd = ('kentucky/uk_daily.py', WORK+'/uk', '--said', 'sheet-data/kentucky_calls.jsonl'); code, said = run(*cmd)
    if code: time.sleep(60); code, said = run(*cmd)
    if code: raise RuntimeError('a main Kentucky source could not be read')
    for path, file in re.findall(r'^SAVE UK(?: ONCE)?: (\S+) (.+?\.json)', said, re.M): save(path, file)


def today(now):
    """Today's saved sheet and Kentucky numbers, when the older of the two was made, and every start time in them."""
    day = f'{now:%Y-%m-%d}'; sheet, uk = ((read(REPLACE[k]).get(day) or {}).get('data') for k in ('sheets', 'uk')); at = lambda v: dt.datetime.fromisoformat(v.replace('Z', '+00:00')).astimezone(ET)
    if not uk or (not sheet and day < LAST_NIGHT): return None
    games = (sheet or {}).get('games', []); others = [q for part in ('hoops', 'other') for team in (uk.get(part) or {}).values() for q in team.get('games', []) if q.get('tip')]
    return min(at(d) for d in (uk['made'], (sheet or {}).get('made_at')) if d), [at(g['tip']) for g in games+others], [at(g['tip']) for g in games if g.get('not_reported')]


def due(now):
    """Why the page needs a refresh now, or None."""
    got = today(now); ago = lambda t: (now-t).total_seconds()/60
    if not got: return "today's numbers aren't in yet"
    made, tips, quiet = got
    if ago(made) < 10: return None
    if any(now < t and -ago(t) <= last and ago(made) > ago(t)+last for t in tips for last, _ in LOOKS): return 'a game starts soon'
    if now.hour*60+now.minute >= 17*60+40 and made.hour < 17: return 'the evening refresh is due'
    if ago(made) >= 100 and any(t > now for t in quiet): return "a team hadn't filed its injury report"


def upcoming(now):
    """Seconds until the next refresh worth staying on for, or None. GitHub drops most of its own timers, so a run that does start carries the page through to the last game."""
    got = today(now)
    if not got: return None
    made, tips, _ = got; mins = lambda m: dt.timedelta(minutes=m); soonest = max(now+mins(5), made+mins(10))
    times = [max(t-mins(aim), soonest) for t in tips for last, aim in LOOKS if made < t-mins(last) and soonest <= t-mins(4)]; wait = min(times, default=now+mins(LONGEST+1))-now
    return None if wait > mins(LONGEST) else int(wait.total_seconds())


def so_far():
    """The live record with both sides on the same games: the winner the model locked that morning, and the favorite at DraftKings' last price before tip-off. avg counts the page's big number, the model and DraftKings averaged at the last refresh before each game."""
    done = [d['data'] for d in read('record/results').values() if d['data'].get('status') == 'final']; R = [r for r in done if r.get('close_right') is not None]; bets = [r for r in done if r.get('test_bet_result') in ('won', 'lost')]; avg = lambda k: round(sum(r[k] for r in R)/len(R), 4)
    shown = {d['data']['date']+g['away']+g['home']: (g['pick'], g['chance']+g['dk']['chance'] > 100) for d in read(REPLACE['sheets']).values() for g in d['data']['games'] if (g.get('dk') or {}).get('chance') is not None}; A = [(shown[k], r['winner']) for r in done if (k := r['date']+r['away']+r['home']) in shown]
    if R: return dict(avg=sum((w == pick) == ours for (pick, ours), w in A), avg_of=len(A), games=len(R), no_price=len(done)-len(R), mine=sum(r['my_right'] for r in R), book=sum(r['close_right'] for r in R), split=sum(r['my_right'] != r['close_right'] for r in R), split_mine=sum(r['my_right'] > r['close_right'] for r in R), brier_mine=avg('brier_mine'), brier_book=avg('brier_book_at_close'), bets_won=sum(r['test_bet_result'] == 'won' for r in bets), bets_lost=sum(r['test_bet_result'] == 'lost' for r in bets), bets_profit=round(sum(r.get('test_bet_profit') or 0 for r in bets)))


def build():
    os.makedirs(OUT, exist_ok=True); last = lambda name, n: [d['data'] for _, d in sorted(read(name).items())[-n:]]
    data = dict(sheets=last(REPLACE['sheets'], 10), trial=last(REPLACE['trial'], 10), trial_results=last(ONCE['trial_results'], 400), uk=last(REPLACE['uk'], 1), live_results=[])
    for s in data['sheets']: s['record'] = so_far()   # the sheet's own count set 15 of the model's games beside 9 of DraftKings'
    json.dump(data, open(OUT+'/data.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':')); shutil.copyfile('site/page.html', OUT+'/index.html'); print('page built:', {k: len(v) for k, v in data.items()}, os.path.getsize(OUT+'/data.json')//1024, 'KB')


if __name__ == '__main__':
    if sys.argv[1:] == ['due']:
        try: why = due(dt.datetime.now(ET))
        except Exception as e: why = f"couldn't tell ({e!r}), so refresh to be safe"
        print('refresh now: '+why if why else 'nothing to refresh yet', file=sys.stderr); print('go='+('yes' if why else 'no')); sys.exit()
    if sys.argv[1:] == ['next']:
        s = upcoming(dt.datetime.now(ET)); print(f'staying on {s//60} minutes for the next refresh' if s else 'nothing close enough to stay on for', file=sys.stderr); print(f'wait={s or ""}'); sys.exit()
    if sys.argv[1:] != ['build']:
        now = dt.datetime.now(ET)
        for name, job in (('NBA', lambda: nba(now) if f'{now:%Y-%m-%d}' <= LAST_NIGHT else None), ('Kentucky', kentucky)):
            try: job()
            except Exception as e: problems.append(f'{name}: {e}')
    build()
    for p in problems: print('::warning::'+p)
    if len(problems) == 2: sys.exit('nothing could be refreshed')
