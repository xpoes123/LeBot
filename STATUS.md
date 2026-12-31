# LeBot status

## Now
- New player (`player.py`, `/play`): Opus 5 without thinking (0.46 s) + Sonnet 5.6 thinking + a local early-buzz model. On the test copy only (`lebot-staging`, VPS localhost:7899).
- Live test 2026-12-25, one frozen version, 1.5 s to answer, strict grading: **560-388 against both teams together, 8 of 10 NSBA 1 games**. Two packets, partly tuned on, so not an unseen test.
- Simulated on NSBA 4 (49 games): 38 won; 26 if students answer the instant the question ends. Older "41 of 49" was graded too kindly.
- It loses on speed: of 68 tossups a human won first, it had the right answer on 54.
- `/duel`: 1v1 tossups page (space bar buzz, score, undo). Browser-tested with replayed server messages; not yet played by a person.
- Since then on the test copy: hint words for Flux picked from the question bank as the reader talks (`ears.py`), and one-word multiple choice answers may buzz at 95%.
  Two rooms replayed live: 104-80 vs 112-68 before, so no live gain shown. Everything runs without errors.
- Where the 68 lost races go (final version, NSBA 1): right answer already back but not sure enough 34, on its way 19, right only later 9, never right 6.
  The "waits for silence" losses were an artifact: the recording stops when the human buzzes.
- **Discord bot** (`bot.py`): `/duel`, `/stop`. Runs on the desktop as user units `lebot-discord` + `lebot-tunnel`, against the VPS test copy. Own venv `~/data/lebot/dcvenv` (`requirements-bot.txt`; davey must stay 0.1.7).
  Hears real people through Discord's encryption (David read 5 questions, 2026-12-25). It beeps, waits to be called on ("LeBot"), answers, hears "correct"/"incorrect", keeps score, goes on by itself; Undo; `bonuses:True` = 10 points to whoever got the tossup.
  Those last parts passed with synthetic speech through the test copy and a fake call (`check_bot.py`), not yet with a person.
  First real games (2026-12-25): 16 of 16 ruled questions right. Called on by voice (silence, then a short word), not by spelling; it had waited up to 8 s. Not yet tried by a person since that fix.
  Multiple choice in the choices' pattern: right wording about 59 of 62 when 85%+ sure after hearing only W (130 bank questions).
  Human buzzes: BUZZ button, or "buzz"/"b" sent in the channel; the earliest Discord timestamp wins, against LeBot's buzz too; also after LeBot's miss. Buzzing by talking was tried with people and removed: it fired at once. Rulings after a human buzz tested through the real server with synthetic speech.
  A misheard "incorrect" ("Dim correct") no longer counts as correct; an unclear ruling waits for the button. The first question after a server restart is slow.
  **First game against people (2026-12-25, two humans, buttons, strong mode, tossups): LeBot 96, humans 64.** LeBot 22 right, 7 misses: 5 were buzzing on chatter, 2 too-early buzzes ("in order to", ", which"), all fixed after. Of the humans' 14, 4 came after a LeBot miss.
  In 3 more LeBot's right answer came back as they buzzed, in 3 it was not sure enough, in 4 it had nothing yet.
  **After the buzz** the Discord game uses words read up to 1.5 s later (was .5): "configuration of [vanadium]" came .86 s after a hunch buzz and was ignored. A buzz below 92% no longer locks its answer. `/duel crazy:True` = strong + confidence 75 (was 40: 4-28 down). On multiple choice a lowered bar only counts once W is being read, and a sentence is never the answer when a letter guess exists.
  **Choice wording (2026-12-25, from a strong player's buzzes):** once W is read, an answer already known in words buzzes at once if it is worded like W (`player.fits`; word for word right on 46 of 46 written questions, but tuned on those), without a new 1.3 s check. Words the question already said are dropped ("elliptical", not "elliptical galaxy": `player.as_choice`).
  Replays about even (written 478/539 vs 477; nsba1 with 1.5 s faster rivals -12 vs -8). Bank of 18,390 multiple choice questions: pairs come as AB, Ab, aB, ab 81%, numbers ascend 84%. Tried, not used: one word at 92% before the choices (even), phrases the bank has as a choice (too few).
  A question used to be cut off after 3 minutes of talking (server limit); 15 now in Discord games.
  **Fast mode (2026-12-25), `/duel fast:True`:** Opus 5.5 `speed: fast`, short prompt, as a third stream that counts only at 70%+ (then as 92%+). Median .79 s vs 1.47 for Sonnet thinking; at 80%+ right on 98 of 99 recorded checks, .45 s sooner when both are sure.
  One NSBA match replayed (19 tossups): 64-16 vs 56-24, with 1.5 s faster rivals 48-32 vs 44-36 (bar picked on this match). 123 of 127 right at 70%+.
  Against the 34 tossups people won by buzzing first on 2026-12-25 (estimated timing): fast mode gets there first on 4, two of them by .2 s. Fast mode is not enough against the stronger player: the answer is usually not sure yet at his buzz. About 10 cents more a question. Opus 5 (the quick stream) fast mode: no access (limit 0). Benchmark cost $4.74.
  **Best-buzz-point retraining (2026-12-25): tried, no gain, not used.** 737 recorded questions, best point = first moment the answer is right and stays right (672 have one, median 74% through; the rules buzz a median 1.6 s after it).
  Trained on half, tested on the other half, points per tossup vs ISOBowl players: rules .89, "right now?" .91, "point reached?" .83-.89, plus the words .89-.91, trained on only the first half of each text .59 (.85-.88 on top of the rules). Perfect hindsight timing 2.26. Flat from about 180 training questions. Scripts and labels: `~/data/lebot/buzzpoint/`.
  **Human buzz points (2026-12-25): tried, no gain, not used.** 3,679 right buzzes on 549 ISOBowl tossups -> "share of good players who have buzzed by this word" (held out: correlation .59; question shape alone .58).
  It does sort LeBot's 70-90% guesses (right 49% where few people buzz yet, ~80% where many do), but adds nothing over the inputs the model has: gain -.02 points per tossup, 8 splits. Only 621 of the bank's 4,608 "buzz" questions have a position.
  **The two strong players' 34 first buzzes:** given the same words LeBot is right within 1.5 s on 23 of the 25 gradable by hand (25 with fast mode), 15 (18) a second earlier. So answers are fine, the moment is the problem.
  Learned bar .80 beats them to 6 (6 right), .71 to 12 (10 right), .62 to 21 (14 right); but on unseen replays points per tossup fall .94 (.89) -> .76 -> .39 -> -.17.
  **Fast mode on two more NSBA matches (2026-12-25, $4.86): it holds.** The 70% bar was picked on L54LJ48LI54 only; on the two new ones it is right 159 of 170 at 70%+. Three matches together, LeBot minus humans, bar .84: +52 -> +88; humans .7 s faster +20 -> +48; 1.5 s faster -4 -> +8. Bar .76: +52 -> +88, +32 -> +64, -8 -> +20. Wrong interrupts 2 -> 2 (new two, .88), 5 -> 4 (.76).
  Checking every .4-.5 s instead of .7 s (proxy: answers .2 s sooner, 306 unseen questions): +.05 +- .05 points per tossup. Not built.
  **Adapts during the game (2026-12-25, Discord default; off with crazy or confidence).** Opponents: who gets each first buzz, and whether they are right -> likely speed and accuracy -> the bar worth most (`bot.best_bar`, table `rival.json`): 84% to start, 76% after a run of fast right buzzes, 92% against slow players.
  Reader: median of the last 8 LeBot interrupts, from the third on: seconds read on after the beep, seconds until called on -> a timing model trained for that (`player.READERS`, `?read=&win=`). David on 2026-12-25: reads on 1.0 s, answer starts 2.6 s after the buzz; the old model assumed .5 and 1.5.
  Simulated games (20 tossups, unseen questions, full rules), points per tossup against now: fast and 90% accurate rivals +.08 to +.14, average ones even (-.05 to +.01), about crazy's level against the fast ones. The model fitted to the reader alone gives +.02 to +.04 against fast rivals. Scripts: `~/data/lebot/buzzpoint/{win,adapt,reader}.py`.
  **`/duel confidence:75`** (server `?bar=75`) lowers only the trained early-buzz bar (normally 88). Replays at 75: .5 s sooner, written 455/539 (476), wrong interrupts 17 (9); net four matches +188 (+232), 1.5 s faster rivals +64 (+64), nsba1 1.5 s faster -4 (-8). Lowering the models' own 92% too was worse everywhere; below 75 (down to 30, for fun) it drops to the bar + 10.
  **Rematch against two strong players (2026-12-25, 24 tossups): LeBot 64, humans 36.** LeBot 13 right, 1 wrong; no penalties. Humans 9 right, 3 wrong interrupts. Insights were on for everyone. Fixed after: an opening heard as "Also seventeen master dancers" was missed (Q17); a pause before anything was asked counted as the end (Q20). Tried, not used: one-word answers before the choices below 95% (slightly worse).
  **1v1 against the stronger player (2026-12-25, 22 tossups): 52-52.** 11 right each, 2 wrong interrupts each. LeBot lost 8 straight races; in 5 it had the right idea already but not the confidence. Q2 was read twice (as Q3), which gave the human 4. Q21 lost to "model choice" (fixed: `player.tidy`).
  **Talking between questions:** `/play?gate=1` ignores everything until a question opening ("toss-up", "physics, short answer", garbled versions too: `player.opening`, 113 of 114 real openings on 2026-12-25, 0 of 5 chatter). Buttons: Pause (hears nothing) and Question started (if an opening is missed). Rereads aren't gated.
  **Insights button** on every `/duel` message: a private panel with the transcript and each model's guesses over time. Live for the reader; players see a question only once it is over. `/duel insights:True` (testing) puts it on every question for everyone, live, with the strong model's reasoning (a separate run just for show: the summary makes a check .36 s slower).
  **Buzzing before the ask** (`player.steady`): no question word needed. Slow model says the same three checks running at 85%, or 80% with the quick one agreeing, or a learned "am I right if I buzz now" number (`learn_hold.py`) is 84%+. Written questions: 59 early buzzes at 88% (were 29 at 90%). Replays about even (four matches +232 vs +240; nsba1 with 1.5 s faster rivals -8 vs -16).
  From David's questions the same day: a pause needs real silence in the sound; the slower model's surer answer beats a newer quick guess; "wants to find out which" is not an ask;
  pattern answers from the end of W (56 of 60 exact at 93%+); lists may be answered in words once item 1 is read (7 of 8, rare). Tried, not used: two- and three-word names before the choices (about half are not word for word),
  the fast model naming a read choice (64-75% right), no early buzz while the models disagree (-8).
  `strong:True` buzzes when both models agree: new buzzes right 23 of 27 on NSBA 4 text, 0.7 s sooner, but no gain in replayed matches even with humans 1.5 s faster. Off by default.
- Live site (main, PRs #67, #69, #70; 2026-12-31): `/` is `home.html`, an intro plus the Nevada 2019 replay as a reel of its 6 best buzzes (video stops on each buzz, spoken answer, Correct card; full match one button away). `/how` is the how-it-works page, charts drawn from the replay data. `/read` restyled. The question tool is at `/lab`. Spoken answers are Chatterbox's default voice, embedded in `home.html` (`VOICE`): swap when a better voice exists. Not on `moonshot` yet: merge main in before deploying it.
- PR #66 (`vod-bench`) is open; the new player is on `moonshot`, which contains it and has no PR yet. The live site still runs the old player (7f5be98).
- **Unseen test, 2019 national championship** (`rNc2Kflrm9k`, rounds 8+9, 43 tossups, test copy at eb8c9f3 not frozen a067336, nothing tuned on it): **124-96** (round 8 72-40, round 9 52-56). 25 right, 8 wrong (7 wrong interrupts, far more than on NSBA), 10 human first.

## Next
1. David: OK to put the new player and `/duel` on the live site? Then play a real person; remove `lebot-staging` afterwards.
2. Decide whether the 2019 national final replaces Nevada on the front page (result under Now); needs a `vod_page.py` adapter for `/play` ticks and new notes/voices.
3. Weak spots: lists (ordering pentane isomers was wrong in nearly every room), multiple choice won by humans before the choice is read.
4. "W 500, x 5,000" (no comma after W) isn't recognised as choices.
5. A real game against the stronger player with `/duel fast:True`, then read the `bar` lines in the log: does it go down, and does it pay?

## Parked
- The Anthropic key in the local `.env` is dead (401); benchmarks use the VPS test copy. Credit is shared with Sage: a live game costs $1.00-1.85.
- The watch page still shows the outdated 272-68.
