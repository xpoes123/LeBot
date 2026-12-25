"""Sonnet 5.6 vs Opus 5.6, head to head on the four untouched matches (live-style recordings, measured delays, no humans).
+4 for a right answer. A wrong interrupt gives the other side 4 and the question; a wrong answer after the end just gives
it the question. Same-moment buzzes at the end split evenly. Bonus = 10 x each model's measured bonus rate."""
import json
import vod_cuts as C
import vod_sim as S

VS = S.NEW + ["pzFvU09-qNQ", "xBDoz923OHg"]
BONUS = {"S": 118 / 122, "O": 117 / 122}


def duel(vs, Ts, To, shift=0.0):
    pts, won, n, skipped, why = {"S": 0, "O": 0}, {"S": 0, "O": 0}, 0, 0, {}
    per = {}
    for a, b in zip(S.load(vs, ".s56live"), S.load(vs, ".live")):
        v, q, x, cs, _ = a
        side = {}
        end = S.end_buzz(q, x, cs)[0] or 1e9
        for k, (row, T) in {"S": (a, Ts), "O": (b, To)}.items():
            pl = [c for c in row[4] if "ok" in c]
            early = next(((c["t"] + c["lat"] + (shift if k == "S" else 0), c["ok"]) for c in pl if c["p"] >= T), None)
            t = min((c["t"] + c["lat"] + (shift if k == "S" else 0) for c in pl if c["p"] >= T), default=1e9)
            ok = next((c["ok"] for c in pl if c["p"] >= T and c["t"] + c["lat"] + (shift if k == "S" else 0) == t), False)
            last = bool(pl and pl[-1]["ok"])
            side[k] = (t, ok, True, last) if early and t < end else (end, last, False, last)
        if not side["S"][2] and not side["O"][2] and q["end"] is None:
            skipped += 1                    # a human cut the reader off and neither bot had buzzed: the rest was never read
            continue
        n += 1
        g = {"S": 0.0, "O": 0.0}
        w = {"S": 0.0, "O": 0.0}
        orders = [("S", "O")] if side["S"][0] < side["O"][0] else [("O", "S")] if side["O"][0] < side["S"][0] else [("S", "O"), ("O", "S")]
        for f, s in orders:
            share = 1 / len(orders)
            if side[f][1]:
                g[f] += 4 * share
                w[f] += share
                tag = f + (" early right" if side[f][2] else " end right")
            else:
                if side[f][2]:
                    g[s] += 4 * share
                if side[s][3]:
                    g[s] += 4 * share
                    w[s] += share
                tag = f + (" early WRONG" if side[f][2] else " end wrong")
            why[tag] = why.get(tag, 0) + share
        for k in "SO":
            pts[k] += g[k]
            won[k] += w[k]
            p = per.setdefault(v, {"S": 0, "O": 0, "Sb": 0, "Ob": 0})
            p[k] += g[k]
            p[k + "b"] += g[k] + 10 * BONUS[k] * w[k]
    return pts, won, n, skipped, why, per


if __name__ == "__main__":
    for Ts, To, sh in ((.9, .85, 0), (.85, .85, 0), (.9, .9, 0), (.9, .85, .3), (.9, .85, .6)):
        pts, won, n, sk, why, per = duel(VS, Ts, To, sh)
        print(f"Sonnet {Ts:.0%} vs Opus {To:.0%}{f', Sonnet {sh}s slower' if sh else ''}: tossup points {pts['S']:.0f}-{pts['O']:.0f}, tossups won {won['S']:.1f}-{won['O']:.1f} of {n} (skipped {sk})")
        if not sh and (Ts, To) == (.9, .85):
            for v, p in per.items():
                print(f"   {json.load(open(C.HERE / f'vods/{v}.json'))['title']:18} tossups {p['S']:.0f}-{p['O']:.0f}   with bonuses {p['Sb']:.0f}-{p['Ob']:.0f}")
            print("  ", {k: round(z, 1) for k, z in sorted(why.items())})
