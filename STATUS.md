# LeBot status

## Now
- Anthropic credit topped up with a new key 2026-12-24 (LeBot and Sage share the balance). Estimate cost before any API benchmark.
- Six Nevada finals labelled with real buzzer times (`vods/`, 114 tossups). `vod_cuts.py` tests buzz rules with no API
  credit: transcript timing (`vod_bench.py --ears`) + answers via `claude -p`.
- LeBot loses on speed, not knowledge: of 31 tossups a human won first, it knew 26. The last word arrives 0.5 s after it is
  spoken, but it buzzes 1.4 s (SA) / 2.2 s (MC) after the end. Humans: median 0.1 s BEFORE the end.
- Opus's own odds are honest: >= 80% was right 93% of the time, on tuning and unseen matches alike.
- Simulated margin per match, all six: today +7.3; 80% odds + Y rule + known end +12.7; if the end were spotted 1 s sooner
  +17 to +21. The locked-in rule (80%, no Y rule) LOST on the unseen matches (-5.3 vs +1.3 today). The +12.7 rule was
  picked after seeing all six, so it needs new matches to confirm.
- Unit cue and end-of-question fix: PR #66, not deployed. Test copy `lebot-staging` still on the VPS (localhost:7899).

## Next
1. Buzz BEFORE the end. `vod_pause.py`: a raw-audio pause spots the end at +0.6 s (was 1.4-2.2 s) but margin only moves
   +7.3 -> +10.7; "?"/choice Z cues alone give +12.0, both +12.7. 19 of the 21 remaining knew-it losses are humans buzzing
   before the reading ends; LeBot already had the right answer in 13 of the 21, at odds 40-92%.
2. Guesser returns answer + own odds in one call; buzz at >= 80%. Replaces Jev's judgement of the guess.
3. Keep the Y rule for fast opponents; drop it for slow ones (EV by opponent pace).
4. Confirm on LADWP matches, then nationals.

## Parked
- The Anthropic key in the local `.env` is dead (401); the benchmark uses the VPS server instead.
