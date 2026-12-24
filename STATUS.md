# LeBot status

## Now
- VOD benchmark (`vod_bench.py`): real match audio through the bot, raced against the players' real buzzers.
- 2019 Nevada final, tossups only, LeBot vs both teams: 52-28 before the unit cue, 52-36 after. Q6 and Q10 flip between
  runs on their own, so single runs are noisy: compare per question, or average several.
- Unit cue (`answerer.unit_cue`): at "..., in watts," solve silently, buzz on an agreed answer. 23/25 on past tossups.
- The unit cue and the end-of-question fix are on `vod-bench`, not deployed. A test copy runs on the VPS as
  `lebot-staging` (localhost:7899, /opt/lebot-staging); remove it after deploying.

## Next
1. EV gate with an opponent-pace curve: Nevada waits for the end, so gambling seconds early loses points (Q5, Q6, Q10).
   Jev said 95% on Q5's coin flip: recalibrate it on clues that fit two answers.
2. Work out the answer from the stem before the choices (Q3, Q4), then match choices as they are read.
3. Lists and vectors: buzz before the last item and take it in the overread (Q7, Q9).
4. More Nevada matches (2017, 2018, 2020), then LADWP, then nationals.

## Parked
- The Anthropic key in the local `.env` is dead (401); the benchmark uses the VPS server instead.
