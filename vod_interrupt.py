"""What is an interrupt worth, with and without bonuses, and how sure should LeBot be? Free: Flux recordings, four matches, 132 tossups.
Opponent model: buzzes when the first real human did, minus `shift` seconds, right with chance `acc`; after a wrong LeBot buzz it hears the rest and is right with chance `late`."""
import itertools, random, sys
sys.argv = [sys.argv[0], "score"]
import vod_ears as E
import vod_ready as R
from vod_preempt import D

BOT_BONUS, BOT_FULL = 9.6, .92       # 96% of 122 bonuses; LeBot's accuracy on a question it hears in full
OPP = {"these humans": dict(shift=0, acc=171 / 348, late=.65, bonus=4.1), "good student": dict(shift=.5, acc=.8, late=.85, bonus=6),
       "top student": dict(shift=1.0, acc=.9, late=.95, bonus=8), "elite student": dict(shift=2.0, acc=.95, late=.97, bonus=8)}


def value(q, t, ok, o, bon, floor=0.0):
    """expected margin of one tossup when LeBot would buzz at t (seconds from the clip start)"""
    B, S = (BOT_BONUS, o["bonus"]) if bon else (0, 0)
    end = q["end"] - q["start"] if q["end"] else 1e9
    ts = (q["buzzes"][0][0] - q["start"] if q["buzzes"] else end + .5) - o["shift"]
    if t < ts:
        return (4 + B if ok else -4 * (t < end) - o["late"] * (4 + S)), 1, int(not ok and t < end)
    return -o["acc"] * (4 + S) + (1 - o["acc"]) * (4 * (ts < end) + BOT_FULL * (4 + B)), 0, 0


def plays(bar, pre=None):
    out = []
    for v, (P, H, cuts, qs) in D.items():
        for q in qs:
            plan = [c for c in P[str(q["n"])] if "ok" in c]
            t, ok, how = E.play(q, H[str(q["n"])], plan, bar)
            for c in plan if pre else ():
                tb = c["t"] + .12
                if tb >= t:
                    break
                if c.get("settled", 0) >= pre[0] and c.get("easy", 0) >= pre[1]:
                    have = [d for d in plan if d["t"] <= tb + .5 and d["t"] + d["lat"] <= tb + E.WIN]
                    t, ok = tb, bool(have and max(have, key=lambda d: d["t"])["ok"])
                    break
            out.append((v, q, t, ok))
    return out


def total(pl, o, bon):
    r = [value(q, t, ok, o, bon) for _, q, t, ok in pl]
    return sum(x[0] for x in r) / 4, sum(x[1] for x in r), sum(x[2] for x in r), [x[0] for x in r]


def breakeven(o, bon, wait=1.0):
    """Sure enough to buzz now rather than hear `wait` more seconds? r = how often this opponent buzzes in that second (measured at LeBot's 70%+ moments)"""
    seen = hit = 0
    for v, (P, H, cuts, qs) in D.items():
        for q in qs:
            ts = (q["buzzes"][0][0] if q["buzzes"] else q["end"] + .5) - q["start"] - o["shift"]
            c = next((c for c in P[str(q["n"])] if "ok" in c and c["p"] >= .7 and c["t"] + c["lat"] < ts), None)
            if c:
                seen += 1
                hit += ts - c["t"] - c["lat"] <= wait
    r = hit / seen
    B, S = (BOT_BONUS, o["bonus"]) if bon else (0, 0)
    win, lose = 4 + B, 4 + o["late"] * (4 + S)
    beaten = -o["acc"] * (4 + S) + (1 - o["acc"]) * (4 + BOT_FULL * (4 + B))
    later = (1 - r) * (.97 * win - .03 * lose) + r * beaten
    return win, lose, r, (later + lose) / (win + lose), lose / (win + lose)


if __name__ == "__main__":
    print("one buzz: right is worth / wrong interrupt costs / chance the opponent buzzes in the next second / break-even vs waiting 1 s / break-even vs giving up the question at 0")
    for n, o in OPP.items():
        for b in (0, 1):
            w, l, r, p, z = breakeven(o, b)
            print(f"  {n:14} {'bonuses' if b else 'no bonus'}: +{w:.1f} / -{l:.1f} / {r:.0%} / {p:.0%} / {z:.0%}")
    bars = (.99, .98, .97, .96, .95, .94, .93, .92, .9, .88, .85, .8, .75, .7)
    pol = {(b, None): plays(b) for b in bars} | {(b, p): plays(b, p) for b in (.95, .92, .9) for p in itertools.product((.9, .8, .7, .6, .5), (.9, .7, .5))}
    print("\nbest bar by simulation (margin a match of 33 tossups)")
    random.seed(1)
    for n, o in OPP.items():
        for b in (0, 1):
            t = {k: total(pl, o, b) for k, pl in pol.items()}
            plain = [k for k in t if k[1] is None]
            pre = max((k for k in t if k[1]), key=lambda k: t[k][0])
            best = max(plain, key=lambda k: t[k][0])
            d = [x - y for x, y in zip(t[pre][3], t[best][3])]
            bs = sorted(sum(random.choices(d, k=len(d))) / 4 for _ in range(2000))
            print(f"  {n:14} {'bonuses ' if b else 'no bonus'}: " + " ".join(f"{k[0]:.2f}:{t[k][0]:+.0f}" for k in plain if k[0] in (.99, .97, .95, .92, .9, .85, .8, .7)) +
                  f" | best {best[0]} {t[best][0]:+.1f} first {t[best][1]} wrong {t[best][2]} | preemptive best {pre} {t[pre][0]:+.1f} first {t[pre][1]} wrong {t[pre][2]} | gain 90% range {bs[100]:+.1f}..{bs[1900]:+.1f}")
