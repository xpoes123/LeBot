"""Fit one odds bar per stage of the question on the six known Nevada matches; leave-one-match-out for an honest score.
  python3 vod_ev.py fit    -> prints the bars and writes ev_bars.json
  python3 vod_ev.py test   -> scores the frozen bars on the untouched matches"""
import collections
import itertools
import json
import re
import sys
import vod_cuts as C
import vod_sim as S

STAGES = ["mc stem", "mc W/X", "mc Y/Z", "sa before the ask", "sa asked"]
LEVELS = [.4, .5, .6, .7, .75, .8, .85, .9, .95, 1.01]
DELAYS = (.7, 1.0, 1.3)          # averaged, so a bar can't win on one lucky tenth of a second
ASKED = re.compile(r"(?i)\b(what|which|who|whom|whose|how (many|much|long|far|fast)|name|identify|find|calculate|compute|determine|give)\b")
HEAD = re.compile(r"(?i)^.*?(short[- ]answer|multiple[- ]choice)( question)?[.,:]?")


def stage(q, txt):
    if q["mc"]:
        return "mc Y/Z" if C.choice_at(txt, 2) is not None else "mc W/X" if C.choice_at(txt, 0) is not None else "mc stem"
    return "sa asked" if ASKED.search(HEAD.sub("", txt)) else "sa before the ask"


def prep(rows, TP):
    """Per question and delay: everything a set of bars needs, with points already worked out for each possible buzz."""
    from vod_bench import outcome
    out = []
    for v, q, x, cs, plan in rows:
        def pts(t, ok):
            r = {"first": {"buzz": {"t": t} if t < 1e8 else None, "ok": ok}}
            if q.get("reread"):
                c = cs[5]
                r["reread"] = {"buzz": {"t": c["t"]} if c and c["t"] else None, "ok": bool(c and c["ok"])}
            b, h, _ = outcome(q, r)
            return b - h
        for d in DELAYS:
            t, ok, *_ = S.buzz(q, x, cs, plan, now=False, TP=TP, delay=d)      # presets and the known end
            nows = [(c["t"] + d, c["p"], STAGES.index(stage(q, c["heard"])), pts(c["t"] + d, c["ok"])) for c in plan if c["t"] + d < t]
            out.append((v, d, pts(t, ok), nows))
    return out


def margin(data, bars, only=None, d0=None):
    tot, seen = 0, set()
    for v, d, fallback, nows in data:
        if (only and v not in only) or (d0 and d != d0):
            continue
        seen.add((v, d))
        tot += next((g for _t, p, s, g in nows if p >= bars[s]), fallback)
    return tot / len(seen)


def fit(data, only):
    best = None
    for start in (.8, .9):
        bars = [start] * 5
        for _ in range(4):
            old = list(bars)
            for i in range(5):
                bars[i] = max(LEVELS, key=lambda L: (round(margin(data, bars[:i] + [L] + bars[i + 1:], only), 6), -abs(L - .85)))
            if bars == old:
                break
        m = margin(data, bars, only)
        if best is None or m > best[0]:
            best = (m, bars)
    return best


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        vs = S.TUNE + S.SEEN
        rows = S.load(vs)
        for TP in (.85, .9):
            data = prep(rows, TP)
            print(f"presets {TP}: one bar .85 everywhere {margin(data, [.85] * 5):+.1f}, .80 {margin(data, [.8] * 5):+.1f}")
            held = []
            for v in vs:
                _, b = fit(data, [w for w in vs if w != v])
                held.append(margin(data, b, [v]))
                print("   left out", v[:6], b, f"{held[-1]:+.1f} (one bar .85: {margin(data, [.85] * 5, [v]):+.1f})")
            m, b = fit(data, vs)
            print(f"  LEFT-OUT AVERAGE {sum(held) / 6:+.1f} | fitted on all {m:+.1f} {dict(zip(STAGES, b))}")
    elif sys.argv[1] == "test":
        cfg = json.load(open(C.HERE / "ev_bars.json"))
        data = prep(S.load(S.NEW), cfg["preset"])
        for v in S.NEW + [None]:
            print(v or "both", f"{margin(data, [cfg['bars'][s] for s in STAGES], v and [v], 1.0):+.1f}")
