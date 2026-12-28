# Carlsen-style Maia-3 chess engine and Lichess bot

A chess engine that imitates **Magnus Carlsen's move choices**. It works in UCI chess programs
such as PyChess, and as a Lichess bot. On 37,767 of his moves from games it never saw, it picks his
exact move **63.7%** of the time and has his move in its top 3 **90.1%** of the time.

> This is an AI imitation of Carlsen's style. It is **not** Magnus Carlsen and is not affiliated with him.

It plays at roughly strong-club / titled-player level and makes human-style mistakes.
Turn on `StockfishFilter` for a stronger "Carlsen + safety net" mode.

## How it works

1. Maia3-23M (a model of human play), fine-tuned on 7,800 of Carlsen's published games, proposes its 12 most
   likely moves. The code calls this network R2.
2. Stockfish 16 scores those moves (depth 10).
3. A small re-ranker trained on Carlsen's games picks the move, following "Matilda"
   ([arXiv 2606.25176](https://arxiv.org/abs/2606.25176)). The code calls the whole engine R4.

Without Stockfish the engine still plays, with the network alone.

| Tested on 37,767 Carlsen moves from games after 1 July 2025 | His exact move | His move in the top 3 | NLL |
|---|---|---|---|
| The full engine (R4) | **63.7%** | **90.1%** | 1.045 |
| The network alone (R2) | 60.2% | 88.2% | 1.157 |
| Plain Maia3-23M | 59.6% | 87.3% | 1.161 |

R4's gain over R2 is 3.5 percentage points (95% CI 3.1 to 3.8).

## Set up

```sh
git clone --depth 1 https://github.com/eugenecustodio/carlsen-style-maia.git   # about 90 MB
cd carlsen-style-maia
python3 -m venv ../env
../env/bin/pip install -r requirements.txt
```

This puts the Python packages in a folder named `env` next to the repository, where `carlsen-engine.sh` looks
for them. If there is no such folder, the script uses your normal `python3`.

For the full engine, also install [Stockfish 16](https://github.com/official-stockfish/Stockfish/releases/tag/sf_16).
The engine looks for it at `/usr/games/stockfish`; set the `StockfishPath` option if yours is somewhere else.

To check that it runs:

```sh
printf 'uci\nisready\nposition startpos moves e2e4 c7c5\ngo movetime 500\nquit\n' | ./carlsen-engine.sh
```

The last line should be `bestmove g1f3`.

## Contents

| Path | What it is |
|---|---|
| `engine/r4-prior.onnx`, `engine/r4-reranker.onnx` | The network (91 MB) and the re-ranker (7 MB), in ONNX. `engine/r4.json` has their metrics and sha256 |
| `engine/carlsen_uci.py` | UCI engine (PyChess, lichess-bot, Arena, Cute Chess, ...) |
| `engine/carlsen_core.py`, `engine/r4.py` | Model + move-choice logic |
| `carlsen-engine.sh` | Starts the engine; point PyChess or another UCI program at it |
| `server.py`, `Dockerfile`, `render.yaml`, `make_config.py` | Lichess bot hosting (Render free tier) |
| `kaggle/`, `start-bot.sh` | Lichess bot hosting on Kaggle, and the script that starts a session |
| `tests/` | UCI compatibility tests: `../env/bin/pip install pytest`, then `../env/bin/python -m pytest -q tests/` |

## Use it in PyChess

Edit → Engines → **New** → choose `carlsen-engine.sh` → protocol **UCI**. Then use it as an
opponent or as the analysis engine (set `MultiPV` 3 to see his top candidates).

## Two ways to play: best day or Carlsen feel

The model is the same in both; `Temperature` only changes how it picks from its Carlsen probabilities.

| | **Temperature 0: "Magnus Carlsen on his best day"** (default) | **Temperature 115, TopP 85: "Magnus Carlsen feel"** |
|---|---|---|
| How it picks | Always his single most likely move | Samples his moves as often as he plays them |
| Plays his exact move | **63.7%** (the highest possible) | 55.1% |
| Plays Stockfish's #1 move (Carlsen: 50.9%) | 59.9%: cleaner than him | **52.0%**: like him |
| Mistakes losing > 10% win chance (Carlsen: 2.0%) | 1.2%: half of his | **2.5%**: close to his |
| Same position, same move? | Always | Varies, as he does |
| Head-to-head, 10 games | **Won 8-2** | Lost 2-8 |
| Use it for | The strongest Carlsen-style opponent; predicting his move | A game that feels like playing the human Carlsen |

Measured on 37,767 of Carlsen's moves from games after 1 July 2025 that the model never saw
(the tuning runs are in the training project, not in this repository). Always taking his most likely move
filters out his occasional errors, so Temperature 0 plays like Carlsen on his best day, every day. Sampling
brings back his variety and his human imperfections, which also lowers the per-move match: any randomness must.
The Lichess bot uses Temperature 0. To play the Carlsen feel in PyChess, set `Temperature` to 115
in the engine's options (`TopP` is already 85).

## UCI options

| Option | Default | Meaning |
|---|---|---|
| `Model` | `r4` | `r4` = the full engine (needs Stockfish 16); `r2` = the network alone |
| `CarlsenStyle` | `auto` | `auto` picks classical/rapid/blitz/bullet Carlsen from the game clock; or fix one; `any` = average Carlsen |
| `Temperature` | 0 | In hundredths. **0 = "Magnus Carlsen on his best day"** (used by the Lichess bot). **115 = "Magnus Carlsen feel"** (human-like). See [Two ways to play](#two-ways-to-play-best-day-or-carlsen-feel) |
| `TopP` | 85 | Percent; with Temperature > 0, sample only from the top moves covering this probability. 85 is tuned for Temperature 115 |
| `MultiPV` | 1 | Number of candidate moves shown |
| `OppoElo` | 2700 | Opponent rating (lichess-bot sends the real one automatically) |
| `StockfishFilter` | false | Veto model moves that lose > 4% expected score vs Stockfish (needs Stockfish) |
| `StockfishPath`, `StockfishDepth` | `/usr/games/stockfish`, 12 | Where Stockfish is (for R4 and the filter); the filter's search depth |
| `Threads` | 1 | CPU threads for the model (local mode) |

## Run it as a Lichess bot on Kaggle (free, no card)

`kaggle/` holds a CPU notebook that downloads this repository and runs the bot for about 11.5 hours.
Before Kaggle's 12-hour session limit, it stops taking new challenges, finishes games in progress and exits.
Relaunch it with `kaggle kernels push -p kaggle/` (or from the notebook page: Save Version → Save & Run All).
The token comes from a **private** Kaggle dataset containing `token.txt`, never from this repository.

The notebook, `kaggle/kernel-metadata.json` and `start-bot.sh` contain the names of the original Kaggle and
Lichess accounts. To run your own bot, replace them with yours.

## Run it as a Lichess bot on Render (needs a card on file)

**What "free" means here.** Render's free web service has 0.1 CPU and 512 MB RAM, enough for this
model at about 1 second per move. It sleeps after 15 minutes without incoming traffic, so
`server.py` pings itself every 10 minutes. 750 free hours a month covers one service running all the time.
The bot plays one game at a time and accepts 3+0 and slower (blitz, rapid, classical).
The Docker image does not include Stockfish, so on Render the bot plays with the network alone (R2).

1. **Create a new Lichess account for the bot.** It must never have played a game. Don't use
   "Magnus" or "Carlsen" in the username, because Lichess forbids impersonation. Say in the profile bio that it is a
   Carlsen-*style* Maia model and link this repository (the AGPL licence requires the source to be available).
2. **Create a token** while logged in as the bot: <https://lichess.org/account/oauth/token/create>,
   tick **"Play games with the bot API" (`bot:play`)**. Keep it secret.
3. **Upgrade the account to a BOT account.** This can't be undone:
   ```sh
   curl -d '' https://lichess.org/api/bot/account/upgrade -H "Authorization: Bearer YOUR_TOKEN"
   ```
4. **Deploy on Render:** <https://dashboard.render.com> → **New → Blueprint** → choose this repository.
   Render reads `render.yaml` (free web service, Docker). When asked, enter:
   - `LICHESS_BOT_TOKEN`: the token from step 2
   - `LICHESS_BOT_NAME`: the bot's username
5. Wait for the build (~3–5 minutes). Then open `https://<service>.onrender.com/`. The status page
   should say **online**, and `/status` should show `"lichess_bot_running": true`.
6. *(Recommended backup)* Create a free job at <https://cron-job.org> that opens
   `https://<service>.onrender.com/healthz` every 10 minutes, in case the self-ping ever stops.

Challenge the bot from another account at `https://lichess.org/@/<bot name>`.

**Free-tier caveats:** Render may restart free instances at any time (the bot reconnects
automatically, but a game in progress can be lost). Render could also change its free-tier rules.
For uninterrupted play, switch `plan: free` to `plan: starter` in `render.yaml` ($7/month, 5× the CPU).

## Licence

AGPL-3.0 (Maia-3 and lichess-bot are AGPL-3.0). If you run this as a public bot, keep this source
code publicly available.
