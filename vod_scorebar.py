"""Move the bar with the score: maximise P(win) by working back from the last tossup. 1 v 1, no bonuses, 23 tossups, ties count half.
Tuned on a random half of the recorded questions, scored on the other half."""
import numpy as np
import vod_equilibrium as Q

N, LIM = 23, 60                     # score gap in units of 4 points, clipped
ROWS = [(b, None) for b in Q.BARS]


def dist(A1, A0, know, ks):
    """P(gap change = -3..3 units) for each (bar, student bar); fractional values split between neighbours"""
    out = np.zeros((A1.shape[0], A1.shape[1], 7))
    for A, w in ((A1, know), (A0, 1 - know)):
        u = np.clip(A[:, :, ks] / 4, -3, 3)
        lo = np.floor(u).astype(int); f = u - lo
        for d in range(-3, 4):
            out[:, :, d + 3] += w * (((lo == d) * (1 - f)) + ((lo + 1 == d) * f)).mean(2)
    return out


def step(V, P):
    """P(win) after one tossup, for every gap: [gap, ...]"""
    pad = np.concatenate([np.zeros(3), V, np.ones(3)])
    look = np.stack([pad[k:k + len(V)] for k in range(7)], 1)       # [gap, change]
    return np.tensordot(look, P, axes=(1, -1))                      # [gap, bar, (student bar)]


START = np.where(np.arange(-LIM, LIM + 1) > 0, 1.0, np.where(np.arange(-LIM, LIM + 1) == 0, .5, 0.0))


def tune(P):
    """both sides see the score: LeBot takes the bar with the best worst case at each state"""
    V, plan = START.copy(), []
    for _ in range(N):
        W = step(V, P)
        i = W.min(2).argmax(1)
        plan.append(i)
        V = W.min(2).max(1)
    return plan[::-1]                                               # plan[k][gap] with k tossups already played


def play(P, plan, adapt):
    """P(win) from 0-0. adapt: the student also picks its best reply at each state; otherwise it holds one bar (its best one)"""
    def run(j):
        V = START.copy()
        for i in plan[::-1]:
            W = step(V, P)[np.arange(len(V)), i]
            V = W.min(1) if j is None else W[:, j]
        return V[LIM]
    return run(None) if adapt else min(run(j) for j in range(P.shape[1]))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for title, slow, know in (("knows 60%, 1 s slower", 1, .6), ("knows 75%, 0.5 s slower", .5, .75), ("knows 80%, 0.25 s slower", .25, .8), ("knows 90%, no thinking time", 0, .9)):
        A1, A0 = Q.matrix(slow, 1, False, ROWS, list(Q.BARS)), Q.matrix(slow, 0, False, ROWS, list(Q.BARS))
        n, res = A1.shape[2], []
        for _ in range(40):
            p = rng.permutation(n); a, b = p[:n // 2], p[n // 2:]
            Pa, Pb = dist(A1, A0, know, a), dist(A1, A0, know, b)
            fixed = [[np.full(2 * LIM + 1, i)] * N for i in range(len(ROWS))]
            best = max(range(len(ROWS)), key=lambda i: play(Pa, fixed[i], True))
            res.append([play(Pb, tune(Pa), True), play(Pb, fixed[best], True), play(Pb, fixed[Q.BARS.index(.92)], True)])
        r = np.array(res); d = r[:, 0] - r[:, 1]
        print(f"\n{title}: chance to win on unseen questions: bar moves with score {r[:, 0].mean():.1%}, one tuned bar {r[:, 1].mean():.1%}, always 92% {r[:, 2].mean():.1%} | moving helps by {d.mean():+.1%} (helped in {np.mean(d > 0):.0%} of splits)")
        plan = tune(dist(A1, A0, know, np.arange(n)))
        print("   gap in points:", "".join(f"{g * 4:+6d}" for g in (-8, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8)))
        for left in (20, 10, 5, 3, 1):
            print(f"   {left:2} left       :", "".join(f"{Q.BARS[plan[N - left][LIM + g]]:6.0%}" for g in (-8, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8)))
