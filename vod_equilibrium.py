"""Equilibrium of the buzzer race, 1 v 1. Each side picks how sure it must be to interrupt; every pair of bars is played on 132 recorded tossups; solve the zero-sum game.
LeBot = Sonnet + Flux recordings with real delays. Student = Opus's recorded guesses and confidence (a stand-in for a strong player's knowledge), but no machine delay:
buzzes `slow` seconds + a 0.3 s reaction after the words are spoken, and knows only a `know` share of the questions."""
import sys
sys.argv = [sys.argv[0], "score"]
import numpy as np
import vod_ears as E
import vod_sim as S
from vod_preempt import D

NOVA_LAG, REACT = .57, .3
BARS = (.98, .95, .92, .9, .85, .8, .7, .6, .5, .4)
PRE = [(b, p) for b in (.95, .92) for p in ((.7, .5), (.5, .5))]
OPUS = {(v, q["n"]): [c for c in plan if "ok" in c and "lat" in c] for v, q, _, _, plan in S.load(list(D), ".live")}
QS = [(v, q, [c for c in P[str(q["n"])] if "ok" in c], H[str(q["n"])]) for v, (P, H, _, qs) in D.items() for q in qs]


def bot(v, q, plan, h, s):
    """-> (interrupt time or None, right?), (end time, right?)"""
    bar, pre = s
    t, ok, how = E.play(q, h, plan, bar)
    fin = E.play(q, h, plan, 2)                    # what happens at the end if it never interrupts
    early = (t, ok) if how == "early" else (None, False)
    for c in plan if pre else ():
        tb = c["t"] + .12
        if early[0] and tb >= early[0]:
            break
        if c.get("settled", 0) >= pre[0] and c.get("easy", 0) >= pre[1]:
            have = [d for d in plan if d["t"] <= tb + .5 and d["t"] + d["lat"] <= tb + E.WIN]
            early = (tb, bool(have and max(have, key=lambda d: d["t"])["ok"]))
            break
    return early, (fin[0], fin[1])


def student(v, q, bar, slow):
    plan = OPUS[v, q["n"]]
    for c in plan:
        if c["p"] >= bar:
            return (c["t"] - NOVA_LAG + REACT + slow, c["ok"])
    return (None, False)


def matrix(slow, know, bonus, rows, cols):
    B, C = (9.6, 8.0) if bonus else (0, 0)
    win, lose = 4 + B, 4 + C
    A = np.zeros((len(rows), len(cols), len(QS)))
    for k, (v, q, plan, h) in enumerate(QS):
        end = q["end"] - q["start"] if q["end"] else None
        cut = (q["buzzes"][0][0] if q["buzzes"] else q["end"]) - q["start"]
        bfin, sfin = bool(plan and plan[-1]["ok"]), bool(OPUS[v, q["n"]] and OPUS[v, q["n"]][-1]["ok"])
        bs, ss = [bot(v, q, plan, h, s) for s in rows], [student(v, q, b, slow) for b in cols]
        lim = min(end, cut + 2) if end else cut + 2        # interrupts happen inside the reading
        for i, ((tb, okb), (eb, eokb)) in enumerate(bs):
            tb = tb if tb is not None and tb < lim else None
            for j, (ts, oks) in enumerate(ss):
                ts = ts if ts is not None and ts < lim else None

                def play(ts, sf, knows):
                    if tb is not None and (ts is None or tb < ts):
                        return win if okb else -4 - lose * sf
                    if ts is not None:
                        return -lose if oks else 4 + win * bfin
                    if not knows:
                        return win * bfin
                    if end is None:                       # recording stops at the human's buzz: call the end an even race
                        first = .5
                    else:
                        first = float(eb < end + REACT + slow)
                    bw = win if eokb or (end is None and bfin) else -lose * sf
                    sw = -lose if sf else win * bfin
                    return first * bw + (1 - first) * sw
                A[i, j, k] = know * play(ts, sfin, True) + (1 - know) * play(None, .25, False)
    return A


def solve(M, n=60000):
    """zero-sum equilibrium by regret matching (row maximises)"""
    r, c = M.shape
    R, Cc, x, y = np.zeros(r), np.zeros(c), np.zeros(r), np.zeros(c)
    for t in range(n):
        p = np.maximum(R, 0); p = p / p.sum() if p.sum() > 0 else np.ones(r) / r
        q = np.maximum(Cc, 0); q = q / q.sum() if q.sum() > 0 else np.ones(c) / c
        u, w = M @ q, -(p @ M)
        R = np.maximum(R + u - p @ u, 0); Cc = np.maximum(Cc + w - q @ w, 0)
        x += p * t; y += q * t
    x /= x.sum(); y /= y.sum()
    return x, y, (M @ y).max(), (x @ M).min()


if __name__ == "__main__":
    rows, cols = [(b, None) for b in BARS] + PRE, list(BARS)
    nm = lambda s: f"{s[0]:.0%}" + (f"+pre{s[1]}" if s[1] else "")
    for title, slow, know in (("average-ish (knows 60%, 1 s slower)", 1, .6), ("good (knows 75%, 0.5 s slower)", .5, .75), ("top (knows 90%, instant)", 0, .9), ("perfect (knows all, instant)", 0, 1)):
        for bonus in (False, True):
            A = matrix(slow, know, bonus, rows, cols)
            M = A.sum(2) / 4
            x, y, hi, lo = solve(M)
            print(f"\n{title}, {'WITH' if bonus else 'no'} bonuses: LeBot {(hi + lo) / 2:+.1f} a match of 33 (gap {hi - lo:.2f})")
            print("   LeBot plays:", ", ".join(f"{nm(rows[i])} {x[i]:.0%}" for i in np.argsort(-x) if x[i] > .03), "| student plays:", ", ".join(f"{cols[j]:.0%} {y[j]:.0%}" for j in np.argsort(-y) if y[j] > .03))
            print("   worst case for fixed bars:", " ".join(f"{nm(rows[i])}:{M[i].min():+.0f}" for i in range(len(rows))))
            if not bonus:
                rng, pick = np.random.default_rng(0), []
                for _ in range(200):                  # redraw the questions: how firm is the best fixed bar?
                    m = A[:, :, rng.integers(0, len(QS), len(QS))].sum(2)
                    pick.append(BARS[int(m[:len(BARS)].min(1).argmax())])
                print("   safest fixed bar over 200 reshuffles:", {f"{b:.0%}": round(pick.count(b) / 200, 2) for b in BARS if pick.count(b)})
