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
1. Build the moonshot rule live (MOONSHOT.md, branch `moonshot`): Opus 5.6 at low effort returns answer + own odds every
   ~0.7 s, buzz at >= 85% or at the known end. Simulated +44 vs -2 a match on two untouched matches, real delays included.
   Leave presets out at first: no measurable gain (+46 without).
2. One paid live-API match to confirm delay and cost (about $2) before switching it on.
3. Nationals benchmark (`rNc2Kflrm9k` audio is downloaded).

## Parked
- The Anthropic key in the local `.env` is dead (401); the benchmark uses the VPS server instead.
