"""Scoreboard: today's bot vs the frozen moonshot rule on every labelled match.  python3 vod_final.py   (free, no model calls)"""
import vod_cuts as C
import vod_sim as S

if __name__ == "__main__":
    vs = S.TUNE + S.SEEN + S.NEW
    old = C.play(vs, C.rule(None, True))
    new = S.score(S.load(vs, ".o56"), TP=.9)          # batched run, 1.0 s delay
    live = S.score(S.load(S.NEW, ".live"), TP=.9)      # one call per check, measured delays
    for v, (b, h, *_r) in zip(vs, old):
        nb, nh = (sum(r[i] for r in new[3] if r[0] == v) for i in (5, 6))
        print(f"{C.json.load(open(C.HERE / f'vods/{v}.json'))['title']:20} today {b:3}-{h:<3} new {nb:3}-{nh:<3}", f"live-style {live[1][v]:+}  UNTOUCHED" if v in S.NEW else "")
    assert live[1] == {"8tAr9lY8zuk": 40, "6PeJtR8a22I": 48}
    assert new[1]["6PeJtR8a22I"] == 48 and new[1]["8tAr9lY8zuk"] == 40
