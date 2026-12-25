"""Other brains for the buzz-now decision, same features, same tests: BRAIN=trees (today) | nn | both | rl.   MEM=1 adds the old-question features (player.memory).
nn: five small neural nets, averaged. rl: fitted policy iteration on the wait-or-buzz game: the value of buzzing now minus the value of waiting,
with opponents drawn from the October ISOBowl buzz times. Compare with   BRAIN=rl MEM=1 python3 vod_mc.py 1.5 .5 both one"""
import json, os
import numpy as np
import player
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BRAIN = os.environ.get("BRAIN", "trees")
MARGIN = float(os.environ.get("MARGIN", 0))      # rl: how many points better buzzing must look
SEED = int(os.environ.get("SEED", 0))
POOL = os.path.expanduser("~/data/lebot/levels/opponents.json")      # [[buzz time / question time, right], ...] first buzz of a room


class NN:
    def __init__(self, X, y, w):
        self.m = [make_pipeline(StandardScaler(), MLPClassifier((24, 12), alpha=.3, batch_size=512, max_iter=25, learning_rate_init=2e-3, random_state=s)).fit(X, y, mlpclassifier__sample_weight=w / w.mean()) for s in range(5)]

    def __call__(self, X):
        X = np.array(X, float)
        return np.mean([m.predict_proba(X)[:, 1] for m in self.m], 0)


class Both:
    def __init__(self, *a):
        self.m = [player.Early(*a), NN(*a)]

    def __call__(self, X):
        return np.mean([m(X) for m in self.m], 0)


class Edge:
    """points gained by buzzing now instead of waiting"""
    def __init__(self, X, y, w):
        self.m = [HistGradientBoostingRegressor(max_depth=3, learning_rate=.05, max_iter=120, min_samples_leaf=60, l2_regularization=5, random_state=SEED).fit(X, y, sample_weight=w),
                  *(make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(24, 12), alpha=.3, batch_size=512, max_iter=20, learning_rate_init=2e-3, random_state=s + 10 * SEED)).fit(X, y) for s in range(2))]

    def __call__(self, X):
        X = np.array(X, float); p = [m.predict(X) for m in self.m]
        return (p[0] + (p[1] + p[2]) / 2) / 2


class RL:
    def __init__(self, items, rounds=4):
        import vod_early as E
        opp = np.array(json.load(open(POOL)), float)
        ep = []
        for plan, heard in items:
            end = heard[-1][0]; ms = [(t, x) for t, x in E.moments(plan, heard) if t <= end + .5]
            if len(ms) < 3:
                continue
            t = np.array([m[0] for m in ms]); X = np.array([player.feats(plan, x, u) for u, x in ms], float)
            right = np.array([E.answer(plan, u) for u in t], float); early = t < end
            h, r = opp[:, 0] * end, opp[:, 1]; h = np.where(opp[:, 0] >= 1, end + opp[:, 0] - 1, h)
            buzz, haz, human = [], [], []
            for i, u in enumerate(t):
                left = h >= u; n = max(1, left.sum())
                buzz.append(4 * right[i] - (1 - right[i]) * (4 * early[i] + 4 * (r[left].mean() if left.any() else 0)))
                nxt = t[i + 1] if i + 1 < len(t) else 1e9
                now = left & (h < nxt); haz.append(now.sum() / n)
                # a human goes first: right costs 4; wrong gives us the rebound (and 4 for an interrupt)
                human.append(float(np.mean(np.where(r[now] > 0, -4, 4 * (h[now] < end) + 4 * right[-1]))) if now.any() else 0)
            ep.append((X, np.array(buzz), np.array(haz), np.array(human), right))
        X = np.concatenate([e[0] for e in ep]); g = np.repeat(np.arange(len(ep)), [len(e[0]) for e in ep]); w = 1 / np.bincount(g)[g]; f = (g * 7 + SEED) % 3 if SEED else g % 3
        go = np.zeros(len(X), bool)
        y = np.concatenate([e[4] for e in ep]).astype(int)
        for k in range(3):                                    # start from today's rule, always judged on questions a model did not train on
            go[f == k] = player.Early(X[f != k], y[f != k], w[f != k])(X[f == k]) >= .88
        for n in range(rounds):
            adv, i = np.zeros(len(X)), 0
            for x, buzz, haz, human, _ in ep:
                m = len(buzz); G = buzz[-1]; adv[i + m - 1] = 1e-6
                for j in range(m - 2, -1, -1):
                    wait = haz[j] * human[j] + (1 - haz[j]) * G
                    adv[i + j] = buzz[j] - wait
                    G = buzz[j] if go[i + j] else wait
                i += m
            if n < rounds - 1:
                for k in range(3):
                    go[f == k] = Edge(X[f != k], adv[f != k], w[f != k])(X[f == k]) >= MARGIN
        self.m = Edge(X, adv, w)

    def __call__(self, X):
        return (self.m(X) >= MARGIN).astype(float)


class Many:
    """RL with four different seeds and question splits, averaged: one seed moves the October score by hundreds of points"""
    def __init__(self, items):
        global SEED
        self.m = []
        for SEED in range(4):
            self.m.append(RL(items).m)

    def __call__(self, X):
        return (np.mean([m(X) for m in self.m], 0) >= MARGIN).astype(float)


def make(items):
    import vod_early as E
    if BRAIN == "rl4":
        return Many(items)
    return RL(items) if BRAIN == "rl" else {"trees": player.Early, "nn": NN, "both": Both}[BRAIN](*E.rows(items))


if __name__ == "__main__":
    import sys
    sys.argv = ["x"]
    import vod_terse as T, vod_mc as M, iso_levels as I
    Q = T.questions("iso"); out = []
    for k, rooms in M.rooms(Q).items():
        end = len(Q[k]["words"]) / I.WPS
        for b in rooms:
            if b:
                t = b[0][0]; out.append([t / end if t < end else 1 + t - end, int(b[0][1])])
    json.dump(out, open(POOL, "w")); a = np.array(out)
    print(len(out), "first buzzes; right", a[:, 1].mean().round(2), "| before the end", (a[:, 0] < 1).mean().round(2), "| time / question, tenths", np.quantile(a[:, 0], [.1, .25, .5, .75, .9]).round(2))
