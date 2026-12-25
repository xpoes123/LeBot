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
