"""Opus 5.6 (85%) vs Sonnet 5.6 (90%), frozen before the 2015 and 2018 LADWP finals were scored. Live-style, measured delays."""
import vod_cuts as C
import vod_sim as S

NEW2 = ["pzFvU09-qNQ", "xBDoz923OHg"]
MODELS = (("Opus 5.6", ".live", .85), ("Sonnet 5.6", ".s56live", .9))


def points(vs, tag, T):
    log = S.score(S.load(vs, tag), T=T, preset=False)[3]
    return {v: (sum(r[5] for r in log if r[0] == v), sum(r[6] for r in log if r[0] == v)) for v in vs}, log


if __name__ == "__main__":
    for name, vs in (("FRESH: 2015 + 2018 LADWP", NEW2), ("earlier untouched: 2012 Nevada + 2016 LADWP", S.NEW)):
        o = C.play(vs, C.rule(None, True))
        print(f"\n{name}\n  today's bot {[f'{b}-{h}' for b, h, *_ in o]} {sum(b - h for b, h, *_ in o) / len(vs):+.1f}")
        for m, tag, T in MODELS:
            rows = S.load(vs, tag)
            cs = [c for *_x, pl in rows for c in pl if "lat" in c]
            L = sorted(c["lat"] for c in cs)
            for t in (T, .8, .85, .9, .95):
                p, log = points(vs, tag, t)
                first = [r for r in log if r[3]]
                print(f"  {m} {t:.0%}{' FROZEN' if t == T and not vars().get('shown') else '':8} {[f'{b}-{h}' for b, h in p.values()]} "
                      f"{sum(b - h for b, h in p.values()) / len(vs):+.1f} | first on {len(first)} of {len(log)}, right {sum(r[4] for r in first)}")
                shown = True
            shown = False
            sure = [c["ok"] for c in cs if c["p"] >= T]
            print(f"     checks at {T:.0%}+: right {sum(sure)}/{len(sure)} | delay median {L[len(L) // 2]} 90th {L[int(.9 * len(L))]}")
    for m, tag, T in MODELS:
        print("\nwrong first buzzes", m, [(r[0][:3], r[1], r[2], str(r[8])[:45], r[9][:32]) for r in points(NEW2, tag, T)[1] if r[3] and not r[4]])
