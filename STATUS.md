# LeBot status

## Now
- VOD benchmark (`vod_bench.py`): real match audio through the deployed bot, raced against the players' real buzzers.
- 2019 Nevada final, tossups only: LeBot 52, both teams 28 (first run about 48-36; it varies). Watch page: `vod_page.py`.

## Next
1. End-of-question hang: with no Deepgram `speech_final` after the last word the bot never buzzes (Nevada Q9, Q14).
2. More Nevada matches (2017, 2018, 2020), then LADWP, then nationals.
3. Early wrong buzzes on the famous clue (Q5: "parietal cells" -> hydrochloric acid at 95%).
4. Balanced mode buzzes multiple choice at Y without hearing Z; Q6 was right in one run, wrong in the other.

## Parked
- The Anthropic key in the local `.env` is dead (401); the benchmark uses the VPS server instead.
