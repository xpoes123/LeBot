"""Buzz, then keep thinking: say the best answer from checks that come back inside the answer window. Free, on recorded checks.
STOP = the reader finishes the word (0.5 s), so a check counts only if its words had arrived by then."""
import sys
import vod_cuts as C
import vod_sim as S
from vod_bench import outcome

END = 1.0      # seconds to answer after a buzz (David, 2026-12-25)
VS = S.NEW + ["pzFvU09-qNQ", "xBDoz923OHg"]


def play(q, x, cs, plan, T, win, faster=0.0, need=0.0):
    good = [c for c in plan if "ok" in c and "lat" in c]
    end = S.end_buzz(q, x, cs)[0] or 1e9
    t = min([c["t"] + c["lat"] - faster for c in good if c["p"] >= T], default=1e9)
    kind = "early" if t < end else "end"
    t = min(t, end)
    back = [c for c in good if c["t"] <= t + (.5 if win else 0) + 1e-6 and c["t"] + c["lat"] - faster <= t + (win if kind == "early" else END) + 1e-6]
    if not back:
        return t, False, kind
    if kind == "early" and not win:
        c = next(c for c in good if c["p"] >= T and abs(c["t"] + c["lat"] - faster - t) < 1e-6)
    else:
        last = max(back, key=lambda c: c["t"])
        c = last if kind == "end" or last["p"] >= T - .1 else max(back, key=lambda c: c["p"])
    return t, c["ok"], kind


def score(rows, **kw):
    pts, wrong, won, first = {}, 0, 0, 0
    for v, q, x, cs, plan in rows:
        t, ok, kind = play(q, x, cs, plan, **kw)
        res = {"first": {"buzz": {"t": t} if t < 1e8 else None, "ok": ok}}
        if q.get("reread"):
            c = cs[5]
            res["reread"] = {"buzz": {"t": c["t"]} if c and c["t"] else None, "ok": bool(c and c["ok"])}
        b, h, how = outcome(q, res)
        pts[v] = pts.get(v, 0) + b - h
        wrong += how == "bot wrong interrupt"
        first += how in ("bot first", "bot only")
        won += how in ("bot first", "bot only", "bot (rebound)")
    return pts, first, won, wrong


if __name__ == "__main__":
    for tag in (".s56live", ".live"):
        rows = S.load(VS, tag)
        print("\n" + tag, len(rows), "tossups;  bar | window | faster -> margins, avg, won by buzzing first, wrong interrupts")
        best = {}
        for win in (0, 1.0):
            for T in (.95, .9, .85, .8, .75, .7, .65, .6, .5):
                p, f, w, bad = score(rows, T=T, win=win)
                best[win, T] = p
                print(f"  {T:.2f} | {win} | 0   -> {list(p.values())} avg {sum(p.values()) / 4:+.1f}  first {f} wrong {bad}")
        for win in (0, 1.0):          # bar chosen on three matches, scored on the fourth
            out = []
            for v in VS:
                T = max((t for w, t in best if w == win), key=lambda t: sum(best[win, t][u] for u in VS if u != v))
                out.append((T, best[win, T][v]))
            print("  left-out:", "window" if win else "no window", out, f"avg {sum(o[1] for o in out) / 4:+.1f}")
        for fast in (.3, .6, .9):
            for T in (.9, .75):
                p, f, w, bad = score(rows, T=T, win=1.0, faster=fast)
                print(f"  {T:.2f} | 1.0 | {fast} -> {list(p.values())} avg {sum(p.values()) / 4:+.1f}  first {f} wrong {bad}")
