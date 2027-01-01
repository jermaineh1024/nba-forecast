# NBA forecast

A daily test of whether a home-built basketball model can keep up with the sportsbooks. Every morning at 10:00 Eastern it locks a forecast for every NBA game beside DraftKings' line at that minute. The next morning it scores all of them, misses included. The bets in this test are pretend. None of this is betting advice.

**See it live: https://jermaineh1024.github.io/nba-forecast/**

## How it's doing

After the first 15 scored games (December 29 and 30, 2026):

| | This model | DraftKings at the close |
|---|---|---|
| Winners right | 12 of 15 | 12 of 15 |
| Brier score (lower is better) | 0.1726 | 0.1398 |

DraftKings is ahead. On 2,942 past games with a closing line, the model picked 69.4% of winners once lineups were known, and the closing line picked 69.5%. No betting edge has been shown.

The big number on the page averages the two. Over 15,046 games since October 2013, that came closer to what happened than either one alone. It doesn't find more winners. The locked morning forecasts in `record/` are still the model by itself.

## What's here

| Folder | What it is |
|---|---|
| `engine/` | The forecast model and the scorekeeper. |
| `reader/` | Reads the league's injury report, the confirmed lineups and DraftKings' prices. |
| `sheet/` | Builds the daily sheet, plus a second player model on trial beside the main one. |
| `kentucky/` | The same idea for every Kentucky Wildcats team. |
| `site/` | The public page, and the program that refreshes it before every game. |
| `pages/` | The first version of the daily sheet's page. It needs its own database, so opened by itself it has no numbers in it. |
| `record/` | Every locked forecast, lineup update and result so far, one per line. |
| `sheet-data/` | The daily sheets, trial forecasts and Kentucky calls saved so far. |
| `tests/` | What was tried, what worked and what failed. Start with `tests/nba/RESULTS.txt`. The test scripts are in `scripts.zip`. |

## Run it

You need Python 3.10 or newer.

```
pip install -r requirements.txt
python3 engine/record.py start work
python3 reader/league.py engine work
python3 engine/record.py lock work
```

The first command after the install downloads this season's games. The next one reads today's injuries and prices. The last one makes the forecasts, and it refuses to run before 10:00 AM Eastern.

For Kentucky:

```
python3 kentucky/uk_daily.py work/uk
```

## Check the record

Each locked forecast carries a fingerprint, so a changed number would show. To check them all:

```
python3 engine/record.py gather work record/games.jsonl record/players.jsonl record/days.jsonl record/updates.jsonl record/update_players.jsonl record/results.jsonl record/result_players.jsonl
```

It should say the originals are untouched and the fingerprints match.

## Where the data comes from

- Box scores and play-by-play: [sportsdataverse](https://github.com/sportsdataverse)
- Injuries and lineups: the NBA's own reports
- Prices: DraftKings' lines as ESPN shows them
- Kentucky: ESPN, the school's schedule pages and the SEC's availability report

## How it stays current

GitHub drops most of its timed runs when it's busy, so `.github/workflows/daily.yml` asks every five minutes from 10 AM to 11 PM Eastern, and most asks end in seconds. The first one that gets through stays on: it runs `site/update.py` in the last 50 and the last 20 minutes before every game, then starts the next run itself. The page also refreshes in the morning, in the evening, and when a team that hadn't filed its injury report may have since. A run scores last night, locks today's forecasts, rebuilds the day's sheet from the newest injury report and prices, and publishes the page. The page always says when it was last updated. Everything in `record/` through December 31, 2026 was copied from the original record. From January 1, 2027 this repo locks its own forecasts.

This project isn't connected to the NBA, the University of Kentucky, ESPN or any sportsbook.
