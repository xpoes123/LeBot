"""92% everywhere, except a lower bar when trailing late (and still able to catch up). Free."""
import numpy as np
import vod_equilibrium as Q
import vod_scorebar as X

I, g = {b: i for i, b in enumerate(Q.BARS)}, np.arange(-X.LIM, X.LIM + 1)


def rule(last, low, lead=None):
    plan = []
    for k in range(X.N):
        left, bar = X.N - k, np.full(len(g), I[.92])
        if left <= last:
            bar[(g < 0) & (g >= -2 * left)] = I[low]
        if lead and left <= last:
            bar[g > 0] = I[lead]
        plan.append(bar)
    return plan


rules = {"always 92%": rule(0, .92), "trailing, last 5: 85%": rule(5, .85), "trailing, last 5: 70%": rule(5, .7), "trailing, last 10: 85%": rule(10, .85), "trailing, last 10: 70%": rule(10, .7),
         "trailing, last 3: 70%": rule(3, .7), "trailing last 5: 70%, leading last 5: 95%": rule(5, .7, .95)}
rng = np.random.default_rng(1)
for title, slow, know in (("knows 60%, 1 s slower", 1, .6), ("knows 75%, 0.5 s slower", .5, .75), ("knows 80%, 0.25 s slower", .25, .8)):
    A1, A0 = Q.matrix(slow, 1, False, X.ROWS, list(Q.BARS)), Q.matrix(slow, 0, False, X.ROWS, list(Q.BARS))
    n = A1.shape[2]
    P, boots = X.dist(A1, A0, know, np.arange(n)), [X.dist(A1, A0, know, rng.integers(0, n, n)) for _ in range(150)]
    base = X.play(P, rules["always 92%"], True); bb = [X.play(p, rules["always 92%"], True) for p in boots]
    print("\n" + title)
    for name, r in rules.items():
        d = sorted(X.play(p, r, True) - b for p, b in zip(boots, bb))
        print(f"   {name:44} win {X.play(P, r, True):.1%}  change {X.play(P, r, True) - base:+.1%}  (90% range {d[7]:+.1%}..{d[142]:+.1%})")
