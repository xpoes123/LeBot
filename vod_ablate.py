"""Which upgrade earned what, on the two matches nothing was tuned on, live-style (one call per check, measured delays)."""
import vod_cuts as C
import vod_sim as S

if __name__ == "__main__":
    o = C.play(S.NEW, C.rule(None, True))
    print("today's bot", [f"{b}-{h}" for b, h, *_ in o], sum(b - h for b, h, *_ in o) / 2)
    for name, tag in (("Opus 4.8", ".o48live"), ("Sonnet 5.6", ".s56live"), ("Opus 5.6", ".live")):
        R = S.load(S.NEW, tag)
        cs = [c for *_x, pl in R for c in pl if "lat" in c]
        L = sorted(c["lat"] for c in cs)
        sure = [c["ok"] for c in cs if c["p"] >= .85]
        print(f"\n{name}: delay median {L[len(L) // 2]} 90th {L[int(.9 * len(L))]} | sure {len(sure)} of {len(cs)} checks, right {sum(sure)} | last check right {sum(pl[-1].get('ok', False) for *_x, pl in R)}/{len(R)} | out tokens {sum(c['out'] for c in cs) / len(cs):.0f}")
        for label, kw in (("end only", dict(now=False, preset=False)), ("odds 85% + end", dict(preset=False)), ("odds + end + presets", {}),
                          ("odds 80% + end", dict(preset=False, T=.8)), ("odds 90% + end", dict(preset=False, T=.9))):
            m, tot, k, _ = S.score(R, TP=.9, **kw)
            print(f"   {label:22}{m:+6.1f} {list(tot.values())} {({' '.join(a): b for a, b in k.items()})}")
