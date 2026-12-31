"""Refreshes the forecasts and builds the public page. GitHub runs this twice a day (.github/workflows/daily.yml).

python3 site/update.py          read the news, score, lock, forecast, then build the page into _site
python3 site/update.py build    only rebuild the page from what's already saved

It only runs the programs in this repo and files what they print. A locked forecast, a result and a Kentucky call are written once and never replaced.
If a source can't be read, the last good sheet stays up."""
import datetime as dt, json, os, re, shutil, subprocess, sys, time
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
WORK, OUT, ET, LAST_NIGHT = 'work', '_site', ZoneInfo('America/New_York'), '2027-04-12'   # the regular season is scored for the last time that morning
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


def build():
    os.makedirs(OUT, exist_ok=True); last = lambda name, n: [d['data'] for _, d in sorted(read(name).items())[-n:]]
    data = dict(sheets=last(REPLACE['sheets'], 10), trial=last(REPLACE['trial'], 10), trial_results=last(ONCE['trial_results'], 400), uk=last(REPLACE['uk'], 1), live_results=[])
    json.dump(data, open(OUT+'/data.json', 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':')); shutil.copyfile('site/page.html', OUT+'/index.html'); print('page built:', {k: len(v) for k, v in data.items()}, os.path.getsize(OUT+'/data.json')//1024, 'KB')


if __name__ == '__main__':
    if sys.argv[1:] != ['build']:
        now = dt.datetime.now(ET)
        for name, job in (('NBA', lambda: nba(now) if f'{now:%Y-%m-%d}' <= LAST_NIGHT else None), ('Kentucky', kentucky)):
            try: job()
            except Exception as e: problems.append(f'{name}: {e}')
    build()
    for p in problems: print('::warning::'+p)
    if len(problems) == 2: sys.exit('nothing could be refreshed')
