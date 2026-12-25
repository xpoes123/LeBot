# Moonshot: LeBot vs whole rooms of Science Bowl teams (started 2026-12-24)

**Delusional:** beat BOTH Nevada finalists combined by 40+ a match, stay positive on LADWP finals nobody has tuned on,
then nationals. **Floor:** a rule that beats today's bot by 10+ a match on matches it was not tuned on.

| Check (simulated, tossups, LeBot minus both teams) | Today | Target |
|---|---|---|
| Nevada tuning matches (2016/17/19) | +13.3 | +40 |
| Nevada other three (2013/18/20; already looked at) | +1.3 | +30 |
| Brand-new matches (LADWP), rule frozen first | ? | > today's bot by 10 |
| Buzzes before the end that are right | ? | >= 80% |
| Tossups lost while knowing the answer | 26 of 114 | <= 8 |

Rules: no Anthropic API credit (`claude -p` + Deepgram only), nothing tuned on the new matches, every rule pays a delay
between hearing words and having an answer. Budget: 3 hours or 15 iterations. Not live until David can see the result.

## Log
| # | Change | Tuning | Other three | New |
|---|---|---|---|---|
| 0 | today's bot | +13.3 | +1.3 | |
| 1 | end of question from audio pause + "?" / choice Z | +18.7 | +6.7 | |
| 2 | odds every 0.7 s, buzz at >= 85% | +25.3 | +18.7 | |
| 3 | + presets ("if I hear X next, the answer is Y") at >= 90% | +25.3 | +20.0 | |
| 4 | one odds bar per stage of the question: REJECTED, +27 fitted but +12 on left-out matches vs +22 for one bar | | | |
| 5 | asking twice and needing agreement: REJECTED, no gain. Same rule on a second recording: +13 / +12, so noise is ~8 points | | | |
| 6 | Opus 5.6 instead of 4.8 (batched; later found to think in 10 of 15 sampled batches, see the live-style rerun) | +45.3 | +24.0 | |

**FROZEN before scoring any new match (2012 Nevada, 2016 LADWP):** Opus 5.6, buzz at own odds >= 85%, presets >= 90%,
known end of question, 1.0 s delay. Compared with the same rule on Opus 4.8 and with today's bot. One run, reported as is.

## Result of the one frozen run
| Match | Today's bot | Same rule, Opus 4.8 | Frozen rule, Opus 5.6 |
|---|---|---|---|
| 2012 Nevada (untouched) | 40-32 | 44-28 | **56-16** |
| 2016 LADWP (untouched) | 80-92 | 96-68 | **100-52** |
| Average margin | -2 | +22 | **+44** |

| Check | Target | Got |
|---|---|---|
| Nevada tuning matches | +40 | +45 (hit) |
| Nevada other three | +30 | +24 (missed) |
| New matches vs today's bot | +10 better | +46 better (hit) |
| Buzzes before the end that are right | 80% | 92% known (66/72), 92% new (33/36) (hit) |
| Lost while knowing the answer | <= 8 of 114 | 21 of 114 (missed) |

## Live-style rerun (the number to trust)
The batched run above let Opus 5.6 think in secret and assumed a 1.0 s delay. Rerun with one question per call, low effort,
each call paying its own measured delay (median 2.1 s, 90th percentile 4 s), same frozen rule: **+44.0** (2012 +40, 2016 LADWP +48).
Without presets +46.0, so presets are not earning their place yet. Presets and end detection without the odds: +12.0.
Sure (>= 85%) and right: 202 of 205 checks. About 11 calls and $0.09 per question at list price (estimate).

Limits: simulated, 51 new tossups, answers after a human's wrong interrupt still come from Opus 4.8, and the matches are on
YouTube so the model may have seen them (it is no better than 4.8 early in questions, which argues against memorising).

## What earned the points (two untouched matches, live-style, `vod_ablate.py`)
Today's bot -2 -> known end of question +2 -> buzz at 85% own odds, still Opus 4.8 +20 -> Opus 5.6 +46.
Sonnet 5.6: +34 at the same 85% bar, +44 at a 90% bar (bar picked after seeing these matches, so confirm on new ones);
median delay 1.6 s vs 2.1 s, half the token price. 85%+ checks right: Sonnet 197/210, Opus 5.6 202/205, Opus 4.8 146/163.
Bonuses: Opus 5.6 116/122, Sonnet 5.6 118/122, humans 50 of the same 122.

**FROZEN before scoring 2015 and 2018 LADWP:** one call per check at low effort, measured delays, known end, no presets.
Opus 5.6 at 85%, Sonnet 5.6 at 90%. Whichever wins on these goes into the test copy; a gap under 10 points is a tie and Sonnet
(faster, half the price) wins ties.

**Result, 2015 + 2018 LADWP (81 fresh tossups, frozen):** today's bot -4.0, Opus 5.6 +20.0 (112-64, 96-104), Sonnet 5.6 +32.0
(120-60, 100-96). Sonnet wins by the rule set beforehand (12 > 10). All four untouched matches: today -3, Opus +33, Sonnet +38.
The first +44 was on the kinder pair. Honest expectation: +30 to +40.

**Bonus misses:** of the 7 bonuses either model ever missed, 3 were the grader or the moderator (limit = 36 marked wrong once; "imide"
question answered 3, 2, 1 as asked; pH of an equal buffer is 4.2, moderator said 3.2). -1.5 V vs "1.5" is a sign the reader dropped.

**Sonnet 5.6 vs Opus 5.6, head to head** (`vod_duel.py`, four untouched matches, no humans): Sonnet wins 3 of 4, 278-234 on tossups,
about 910-708 with bonuses. It is decided by speed: slow Sonnet by 0.3 s and Opus wins 276-232. Measured delays come from
`claude -p`, so the live API could flip it.

**Live match through the real API** (`vod_odds.py`, test copy, 2016 LADWP, real-time audio, timed bonuses, one run each):
| | tossups | with bonuses | tossups won | bonuses | check delay median / 90th | cost |
|---|---|---|---|---|---|---|
| Sonnet 5.6 at 90% | 112-48 | 272-68 | 24 of 35 | 26/26, median 1.4 s | 1.5 / 2.5 s | $0.83 |
| Opus 5.6 at 85% | 104-48 | 264-68 | 23 of 35 | 26/26, median 1.8 s | 2.1 / 3.4 s | $1.75 |

Sonnet buzzed first on 19 of 35, Opus on 16; against each other 84-68 on tossups. The 0.6 s speed gap from `claude -p` holds on the API.
Not a fresh match: Sonnet's bar was picked partly on it. 700 checks, no failed calls. Prompt has no presets.
Known miss: "W 500, x 5,000" (no comma after W) isn't seen as choices starting, so Q25 waited for silence.

## 2026-12-25: why humans still win some, and what fixes it
Answer window is now 2.2 s: the 75th percentile of 348 human buzz-to-answer times in the videos (median 1.9, `vod_anstime.py`).
Under it the live match is Sonnet 258-72 (its #28 rebound answer took 2.5 s), Opus 264-68.
All four matches, Sonnet 5.6, tossups, margin a match, bar chosen on the other three (`vod_ears.py`, `vod_jev.py`):
| change | margin | beat humans | wrong interrupts |
|---|---|---|---|
| nova-3 ears (today) | +50 | 68 of 132 | 3-5 |
| **Flux ears, bar 95%** | **+66** | 82 | 4 |
| Flux + Jev alone decides | +48 | 65 | 9 |
| Flux + Sonnet and Jev must agree | +46 | 63-83 | 5-8 |
| Flux + average of the two | +53 | 72 | 6 |
- Word delay in 2016: nova-3 0.57 s median / 1.06 s 90th, Flux 0.06 / 0.25 (`vod_flux.py`).
- Rejected: asking "will I be right by the time I speak?" (`vod_ready.py`, more wrong interrupts); Jev as judge (tells right from
  wrong 0.67 vs Sonnet's own 0.85, on checks where Sonnet is at least 50% sure).
- Worse audio (2016, nova-3, bar 90%): clean +76, far mic +64, 1.35x reading +64, awful room +8 (28% of words changed, 6 wrong interrupts).
- Memorised? (`vod_memory.py`) Asked for the four choices from the stem, both models got all four in 1 of 122; no sign of recitation.
  Not proof: the matches are old and public, and NSBA-4 has been public since July 2026, before the October 2026 cutoff.

**Preemptive buzz** (`vod_preempt.py`, Flux, Jev reads the words alone, Sonnet answers in the 2.2 s window): no gain. Best setting +65 vs +66
without. 39 of 45 preemptive buzzes were right, but net it wins 3 new tossups and throws away 2, plus 1 extra wrong interrupt. None of the
seven 2016 tossups still lost on speed changed except #33.

## Interrupt value and equilibrium, 1 v 1 (`vod_interrupt.py`, `vod_equilibrium.py`)
No bonuses: right +4, wrong interrupt about -7.4 to -8 against a student. With bonuses: +13.6 / about -12.5 to -15.
Opponent = Opus's recorded guesses with human reaction time (a model, not real people). Both sides choose a bar; zero-sum equilibrium:
| student | no bonuses: LeBot's bar, margin | with bonuses |
|---|---|---|
| knows 60%, 1 s slower | 92%, +35 | 92%, +135 |
| knows 75%, 0.5 s slower | 85% (with 25% preemptive), 0 | 70%, +46 |
| knows 90%, no thinking time | 60%, -49 | 50%, -67 |
92% is within about 2 points of the best against the first two without bonuses. The bar matters less than speed.

**Bar that moves with the score** (`vod_scorebar.py`, `vod_scorerule.py`, 23 tossups, no bonuses, maximising P(win), student also adapts):
hold 92% until late; lower it only when trailing late. Worth +0.5 to +1.7 points of win chance over one bar tuned on the same half of the
questions, and the fully tuned table loses to a flat 92% on unseen questions, so use a simple rule, not the table.

## Real opponents: how strong, and should the bar follow? (`iso_levels.py`, `vod_levels.py`, `strength.py`)
Data: ISOBowl Oct 2026 (922 tossups, 397 students with 40+ tossups, in `~/data/lebot`, not committed: names) and Stanford/JHU/DASONI 2026
(794 tossups, teams). Level = right minus wrong first buzzes per tossup. Alone, a strong student interrupts about 19% of tossups, an elite one
(top 4%, 16 students) 26%, and buzzes at all on 61% / 78%.
Sonnet (claude -p, text only, 150 of those tossups, checks every 2 words, 2.7 words/s, no audio errors) vs simulated students, 23 tossups, 1 v 1,
no bonuses, held-out questions. Points / chance to win:
| student | after-the-end reaction as assumed first: 92% / 95% bar | harsh: anticipates the end; invented levels 20 points more accurate |
|---|---|---|
| strong | +66 / +70, 100% | +59 / +60, 100% |
| elite | +61 / +63, 100% | +51 / +49, 100% |
| invented: elite, 2x the rate | +50 / +50, about 100% | +20 / +12, 84% / 72% |
| invented: elite, 4x the rate | +35 / +33, 95% | -4 / -15, 43% / 21% |
- Preset, learning, or both: -0.3 to +3.8 points on average over flat 92%, all of it against weak students it beats anyway; against the two
  hardest levels every version is WORSE than flat 92%. Rejected. It is also slow to learn: right level only 24-43% of the time after 23 tossups.
- Speed pays: harsh case at 92%, 0.25 / 0.5 / 1 s faster checks give 88 / 92 / 93% vs 2x, 50 / 59 / 65% vs 4x (from 84% and 43%).
- Too rosy: no transcription errors, buzz times after the end are assumed, one student's timing is inferred from rooms of up to 8.
- Memorised? Middle-school tossups written Dec 2026 (after the cutoff): 93% right with the whole question vs 95% on public sets to 2022; right
  when 92%+ sure 187/202 vs 177/190. No sign of it.

## Flux on the test copy, live 2016 replay (real audio, API and delays; tossups only, one run)
| | tossups | won |
|---|---|---|
| nova-3, 90% bar, 2.2 s window | 108-52 | |
| Flux, 92% bar, 2.2 s window | 112-44 | 24 of 35 |
Flux won #17 and #32, but lost points on #24's rebound. #11 was first a false end (reader paused after "multiple choice."), 0-8; fixed (`started()`) and that one
question rerun, 0-4. As first run: 112-48. About $1.09 of API credit.

## NSBA season 1 (2022, online, casual reading): `vod_label.py`, `vod_nsba.py`, 3 games, 62 tossups
Real Flux transcripts, Sonnet by claude -p, LeBot's end rules including false ends. Points vs both teams together, bar 92%: 64-32, 52-28, 36-52 = 152-112, won 33 of 62.
Buzz time = 0.7 s before the moderator says the name (assumed). Two of the games share questions. Public since 2022, so the questions may be in training data.
Heard in full: right on 40 of 44 clean, 38 of 44 on Flux. Transcription costs little; speed is what loses.

## Buzz first, answer after (`vod_quick.py`, `vod_terse.py`, `vod_early.py`)
Two Sonnet streams: thinking (today's) and quick (answer only: 0.71 s median vs 0.93 s side by side, 89% vs 73% inside 1.5 s, right 50% vs 54%, 70 of 76 right when 92%+ sure).
Haiku 5.5 was slower (1.57-2.04 s) and worse. A local model (logistic + boosted trees, 431 tossups, no call) predicts "if I buzz now, is the answer right inside the window?",
counting checks in flight and 0.5 s of words after the buzz. Settings picked on the four matches (each left out of training), then NSBA season 1 (62 tossups):
| answer window | today's rule | early buzz, one stream | two streams, no early buzz | both |
|---|---|---|---|---|
| 1.5 s | 148-112 | 148-112 | 164-100 | 168-96 (early bar 90%) |
| 2.2 s | 156-108 | 160-108 | 168-100 | 180-92 (early bar 86%) |
Quick stream alone may buzz at 95%. The lost game (SB vs ST, 36-52) becomes 48-40 / 56-32. Holds with human buzzes shifted 0.3 s either way. Early buzzes right 21 of 25 / 56 of 64.
Four matches: 400-176 -> 408-168 / 416-160. Caveats: simulated; quick delays scaled x1.09 to the old recordings; NSBA was looked at in earlier, simpler versions of
this test, so it is held out of fitting but not pristine; 62 tossups, so a few questions decide it. About 70% more API cost per question.

## 1 v everybody: NSBA season 1 and NSBA 4 (`nsba_field.py`, `nsba4.py`)
Two Sonnet streams + early buzz, settings frozen before these seven extra rooms and NSBA 4 were looked at. Points vs both teams combined.
| | 1.5 s window | 2.2 s window |
|---|---|---|
| NSBA 1 (10 rooms, 2 packets, real audio through Flux) | 9 of 10 games won | 10 of 10 |
| NSBA 1, earliest right buzz against all 5 rooms of a packet (~40 students) | 12 of 44 tossups | 13 of 44 |
| NSBA 4 (49 games, exact buzz words, perfect text) | 33 of 49 games, 3140-2460 | 33 of 49, 3164-2460 |
| ... students answer 0.0 s after the last word instead of 0.5 | 26 of 49, 2892-2708 | 28 of 49, 2924-2700 |
| NSBA 4, earliest right buzz against the whole field (up to 6 rooms) | 73 of 239 (31%) | 77 of 239 (32%) |
Weak spot: "identify all" and ordering questions, first against the field on 3 of 55; short answer 41%.
Answer keys joined across rooms (majority ruling); "red" was Y in one room's labels and is Z, which moves SB vs ST to 44-48 (1.5 s) / 52-40 (2.2 s) from 48-40 / 56-32.
Caveats: NSBA 1 buzz times assume 0.7 s from buzz to name call; NSBA 4 reads at an assumed 2.7 words/s without mis-hearing; both sets are public, so they may be in training data.

> **Correction 2026-12-25:** multiple choice in the two sections around this note was graded too kindly (a paraphrase of a choice counted; rule 3-3 wants the letter or the choice as read),
> and answer delays were simulated as 0.70 s when the API really takes 1.1-1.3 s. The strict, real-delay numbers are in the last section.

## List questions: buzz at the last item (`vod_lists.py`)
"Identify all" and ordering questions have no "?", so LeBot used to wait for silence. New rule: buzz one word into the LAST item and answer from what has been heard. The
"+1 word" was picked on 90 ISOBowl Oct 2026 lists at 1.5 s (1704-2848 before, 3436-1288 after; at 2.2 s "+0" was slightly better there), then used on NSBA:
| | 1.5 s window | 2.2 s window |
|---|---|---|
| NSBA 4, 55 list questions | 520-800 -> 840-528 | 596-724 -> 840-528 |
| NSBA 4, all 49 games | 33 -> 41 won, 3484-2180 | 33 -> 39 won, 3432-2256 |
| ... students answer 0.0 s after the last word | 26 -> 27 won | 28 -> 28 won |
| NSBA 1, 10 games, all tossups | 608-332 -> 620-336 | 628-328 -> 640-328 |
Answering in words BEFORE the items are read ("all but hydroboration", "1, blueschist, the other one"): prompts that allow it, answers judged by Opus against the full
list. Every threshold tried (70-97% sure, once or twice in a row) scored worse than never doing it on the October lists. The model is overconfident there: 80%+ sure was right 56 of 77.
Its usual miss is a true member that isn't on the list, or answering another part of the question. The prompt that allows words also did worse than the numbers-only prompt on NSBA 4 (764-580), so it is not used.
2027 rules: list answers may be names, numbers or positions ("the last one"), enough to tell the choices apart (appendix f); the rule speaks of "all choices that satisfy a
property", ordering isn't mentioned. MULTIPLE CHOICE is stricter (3-3): the letter, or the choice exactly as read, so no paraphrased choice before it is read.
After being recognised a player gets a natural pause of up to 2 s (5-3), so the 1.5 s window is on the safe side.

## The player, strict grading, real delays, ten live games (2026-12-25 night; `player.py`, `/play`, `/duel`)
Changes: quick stream is now Opus 5 with thinking off (0.46 s median, 65% right on 80 transcripts; Sonnet 5.6 quick was 1.28 s, 62%); words never buzz alone in multiple choice, a heard choice that
matches the known answer does; nothing buzzes on "sure" before the words ask something; the early bar drops from 88% to 60% once the question is over; longer pause while choices or list items are still to come.

**Live** (NSBA 1 recordings streamed through Flux and the real API on the test copy, 1.5 s window, strict grading, points vs both teams together, one frozen version, 409f8a2):
48-56, 68-32, 68-28, 60-48, 64-24 (packet 1), 52-28, 56-32, 60-40, 52-48, 32-52 (packet 2) = **560-388, 8 of 10 games**, 206 tossups.
- Of 68 tossups a human simply won first, LeBot had the right answer on 54, just later. 9 wrong interrupts.
- The first six rooms were first played on earlier versions: 348-236 then, 344-236 on the final one. One room went from 60-40 to 48-56 between runs, so a single game says little.
- NOT unseen: rooms of a packet share most questions, only two packets, and the fixes came from reading mistakes in the first six. Public since 2022. Buzz time assumes 0.7 s from buzz to name call.

**Simulated** (1.5 s window, NSBA 4, 49 games, perfect text): 38 of 49 won, 3404-2228; if students answer 0.0 s after the last word: 26 of 49, 2864-2768. The final rule changes scored NSBA 4 before and after, so it is no longer untouched.

Tried, no gain: Opus 5 at every new word instead of every 0.7 s (NSBA 4 38 -> 35 games, NSBA 1 +20 points, twice the calls); answering with an older, surer check; asking for a surer answer before the
last-item buzz (much worse); Opus 5.6 or 5.5 as the slow stream (74% / 72% right vs 70% on 100 transcripts, within noise, median 1.51 / 2.17 s vs 1.26); shorter pauses at the end.
Transcription: Flux shows a word 0.32 s after it is spoken (median), so it is not the main delay.

## Dictionary, memorised questions, neural net, RL (2026-12-25, `ears.py`, `vod_hints.py`, `vod_recall.py`, `vod_brain.py`)
The bank index leaves out every source a test match was read from (`vod_ref.py`, leaks list).
- **Hint words** (Flux keyterms, swapped mid-question from the 40 most similar bank questions): rare science words heard 325/346 vs 326 (NSBA packet 1), 417/434 vs 408 (packet 2), 472/481 vs 470 (Nevada/LADWP). Kept.
  Fixed list per category: 326, 413, 470. "multiple choice" itself heard equally often. Fix-by-sound skipped: about 5% of rare words are missed and the models read through many of them.
- **Memorised answers:** the closest old question has the answer in 6-10% of cases near the end; right when Opus 5 is wrong: 0.4-2.6%. Not an answer source.
  As a second opinion: Opus 80-92% sure is right 93-95% when a similar old question has the same answer, about 80% otherwise (both text sets). As a buzz rule (80% + agreement): October +52, four matches 0, NSBA 4 +0 to +8. Not used.
- **Neural net** (five small MLPs) for the buzz decision: worse on the four matches at every bar (+160 to +188 vs +220). Rejected.
- **RL** (fitted policy iteration on wait-or-buzz, opponents from October buzz times): October +268 to +620 over four seeds (90% ranges include 0), four matches -8; frozen, then NSBA 4 38 -> 35 games, 26 -> 22 with instant students. Rejected: it fitted the October opponents.
- **One-word multiple choice answers before the choices at 95%:** NSBA 1 +20, NSBA 4 +16, October 0, four matches -8. Kept, small.
