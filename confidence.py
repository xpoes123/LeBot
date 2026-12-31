"""Turning the model's "stated confidence" into a measured probability, and scoring it in points. Offline, recorded data only. See CONFIDENCE_PROTOCOL.md.
  python3 confidence.py split | probs | points | unruled | final   [text sets, default: iso fresh nsba4 ssb]
split: lock 20% of questions (by source and type, fixed seed) -> confidence_locked.json. Only `final` scores them
probs: one row per thinking check, label = that guess was judged right; grouped 5-fold CV on the other 80% -> confidence.json
points: buzz rules from a ladder of baselines replayed on the 14 recorded matches, out of fold -> confidence_points.json
unruled: nationals answers that have no ruling yet (put them in confidence_nationals_ruled.json)
final: once: the locked 20% and the 2019 nationals replay -> confidence_final.json"""
import collections, json, re, sys
from pathlib import Path
import numpy as np

CMD = sys.argv[1] if len(sys.argv) > 1 else "probs"
TEXT = sys.argv[2:] or ["iso", "fresh", "nsba4", "ssb"]      # text question sets in ~/data/lebot/levels/, by name
sys.argv = ["x", "1.5", ".5"]
import vod_early as E
import player as P
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

B, N, C, LV = E.B, E.N, E.C, E.LV
SEED = 20261231
TEN = "7V2sxvkgr4Y Dr0TMJThSLE Llv9yADVLGU Hj7e3SmjrBU ne22Z4u0z8U L54LJ48LI54 PG1B47M-ZJ0 KsFIvkc0UKE zQ1NCAQNXsA xZ3f6cYMoYw".split()
MATCHES = list(E.FOUR) + TEN
NATS = "rNc2Kflrm9k"
CATS = ("biology", "chemistry", "physics", "math", "earth", "energy")
LOCK = C.HERE / "confidence_locked.json"
OPP = np.array(json.loads((LV / "opponents.json").read_text()), float)      # [buzz time / question time, right] of the first human buzz of a room
ROOM = {(v, str(n)): f"nsba1:{pk}:{i}" for pk, qs in json.loads((C.HERE / "vods/nsba1_map.json").read_text()).items() for i, r in enumerate(qs) for v, n in r.items()}
qid = lambda v, n: ROOM.get((v, str(n)), f"{v}:{n}")      # the same packet question read in two rooms is one question

# ---- features: everything is known at time t

BASE = P.feats                      # the 19 numbers the player's model sees now (0, 1, 3, 16, 17 come from stated confidence; 2 is the current guess streak)
LOGIT = lambda p: float(np.log(np.clip(p, .02, .98) / (1 - np.clip(p, .02, .98))))


def rich(plan, txt, t):
    """BASE plus category, the guess itself, how the stated number has moved and how often the guess has flipped"""
    back = [c for c in plan if c["t"] + c["lat"] <= t]
    a = back[-1] if back else None
    base = BASE(plan, txt, t)
    head = txt[:45].lower()
    ans = str(a["a"]) if a else ""
    keys = [P.norm(c["a"])[:12] for c in back]
    mc, choices = base[10], base[11]
    return base + [next((i + 1 for i, c in enumerate(CATS) if c in head), 0), LOGIT(a["p"] if a else 0), len(ans.split()), bool(re.search(r"\d", ans)), bool(mc and not choices),
                   sum(k == keys[-1] for k in keys[-6:]), len(set(keys[-6:])), (a["p"] - back[-2]["p"]) if len(back) > 1 else 0, float(np.mean([c["p"] for c in back[-4:]])) if back else 0,
                   sum(x != y for x, y in zip(keys, keys[1:]))]


NOSELF = [i for i in range(29) if i not in (0, 1, 3, 16, 17, 20, 26, 27)]      # nothing that comes from the number the model states
P.feats = E.feats = rich                                                       # the player and the training moments both see this; narrower models cut their columns

# ---- models: fit(X, y, weight) then call(X) -> probability


class Sk:
    def __init__(self, make, cols=lambda X: X, seeds=1):
        self.make, self.cols, self.seeds = make, cols, seeds

    def fit(self, X, y, w):
        Z, even = self.cols(np.asarray(X, float)), np.ptp(w) == 0
        self.m = []
        for s in range(self.seeds):
            m = self.make(s)
            if "mlpclassifier" in getattr(m, "named_steps", {}):      # no sample weights there: draw rows by weight instead
                i = slice(None) if even else np.random.default_rng(s).choice(len(Z), len(Z), p=w / w.sum())
                m.fit(Z[i], y[i])
            elif hasattr(m, "steps"):
                m.fit(Z, y, **{m.steps[-1][0] + "__sample_weight": w})
            else:
                m.fit(Z, y, sample_weight=w)
            self.m.append(m)
        return self

    def __call__(self, X):
        Z = self.cols(np.asarray(X, float))
        return np.mean([m.predict_proba(Z)[:, 1] for m in self.m], 0)


class Cur:
    """the player's model as built now: logistic + boosted trees on 19 numbers"""
    def fit(self, X, y, w):
        self.m = P.Early(np.asarray(X, float)[:, :19], y, w); return self

    def __call__(self, X):
        return self.m(np.asarray(X, float)[:, :19])


class Raw:
    def fit(self, X, y, w):
        return self

    def __call__(self, X):
        return np.asarray(X, float)[:, 0]


def interactions(X):
    return np.hstack([X, np.delete(X, 10, 1) * X[:, 10:11]])      # every feature again for multiple choice, instead of a model per slice


logistic = lambda cols=lambda X: X: Sk(lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=4000)), cols)
trees = lambda cols=lambda X: X: Sk(lambda s: HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=150, min_samples_leaf=60, l2_regularization=5, random_state=s), cols)
mlp = lambda hidden, alpha, early, it: Sk(lambda s: make_pipeline(StandardScaler(), MLPClassifier(hidden, alpha=alpha, batch_size=128, max_iter=it, early_stopping=early, random_state=s)), seeds=5)
MODELS = {
    "stated confidence, as is": Raw,
    "Platt on stated confidence": lambda: logistic(lambda X: X[:, [20]]),
    "current model (19 numbers)": Cur,
    "logistic, features x multiple choice": lambda: logistic(interactions),
    "boosted trees": trees,
    "neural net (16)": lambda: mlp((16,), .03, True, 400),
    "neural net (32,16)": lambda: mlp((32, 16), .1, False, 40),
}
NOSELF_MODEL = lambda: trees(lambda X: X[:, NOSELF])

# ---- data


def data():
    """every recorded tossup -> (question id, source, plan, heard)"""
    out = []
    for f in TEXT:
        D = json.loads((LV / f"{f}.json").read_text())
        T = json.loads((LV / f"{f}-terse.json").read_text()) if (LV / f"{f}-terse.json").exists() else {}
        for k, p in D.items():
            if plan := E.merge(p, T.get(k, [])):
                out.append((f"{f}:{k}", f, plan, [[c["t"], c["heard"]] for c in plan]))
    for v in MATCHES:
        for k, (plan, heard) in E.match(v).items():
            out.append((qid(v, k.split("|")[0]), v, plan, heard))
    return out


def split():
    assert not LOCK.exists(), "the locked set is chosen once"
    strata = collections.defaultdict(set)
    for q, src, plan, heard in data():
        s = q.split(":")[1] if q.startswith("nsba1:") else src
        strata[s, "mc" if B.is_mc(heard[-1][1]) else "short"].add(q)
    rng, locked = np.random.default_rng(SEED), []
    for k in sorted(strata):
        ids = sorted(strata[k])
        locked += [ids[i] for i in rng.permutation(len(ids))[:round(.2 * len(ids))]]
    total = len(set().union(*strata.values()))
    LOCK.write_text(json.dumps({"seed": SEED, "of": total, "ids": sorted(locked)}, indent=0))
    print(len(locked), "of", total, "questions locked")


def locked():
    return set(json.loads(LOCK.read_text())["ids"])


def folds(items):
    ids = sorted({x[0] for x in items} - locked())
    return {q: int(f) for q, f in zip(ids, np.random.default_rng(SEED).permutation(len(ids)) % 5)}


def after_cutoff():
    """the fresh questions written in December 2026, after both models' training cutoffs"""
    D = Path.home() / "data/lebot/isobowl/questions"
    out = set()
    for k in json.loads((LV / "fresh.json").read_text()):
        if (D / f"{k}.json").exists():
            j = json.loads((D / f"{k}.json").read_text())
            if j.get("question", j).get("createdAt", "")[:7] == "2026-12":
                out.add(f"fresh:{k}")
    return out


def table(items):
    """one row per thinking check, at the moment it comes back"""
    full = collections.defaultdict(int)                  # words in the longest reading: only for slicing results, never a feature
    for q, src, plan, heard in items:
        full[q] = max(full[q], max(len(h[1].split()) for h in heard))
    new = after_cutoff()
    X, y, g, meta = [], [], [], []
    for q, src, plan, heard in items:
        for c in plan:
            if c.get("quick"):
                continue
            t = c["t"] + c["lat"]
            txt = next((h[1] for h in reversed(heard) if h[0] <= t), c["heard"])
            X.append(rich([d for d in plan if d["t"] <= c["t"]], txt, t)); y.append(bool(c["ok"])); g.append(q)
            X[-1][0], X[-1][20] = c["p"], LOGIT(c["p"])      # the check being judged, even if a later one overtook it
            third = min(2, int(3 * (len(c["heard"].split()) - 1) / full[q]))
            head = c["heard"][:45].lower()
            meta.append({"text": "clean text" if src in TEXT else "speech-to-text", "type": "multiple choice" if B.is_mc(c["heard"]) else "short answer",
                         "position": ("first", "middle", "last")[third] + " third", "category": next((c for c in CATS if c in head), "other"),
                         "written": "after the training cutoffs" if q in new else "before or unknown"})
    return np.array(X, float), np.array(y), np.array(g), meta


def moments(items):
    """every moment something changes, with "buzz now: would the answer be right?" -> X, y, per-question weight, question, words so far"""
    X, y, w = E.rows([(plan, heard) for _, _, plan, heard in items])
    g, txts = [], []
    for q, _, plan, heard in items:
        for t, txt in E.moments(plan, heard):
            if t <= heard[-1][0] + .5:
                g.append(q); txts.append(txt)
    assert len(g) == len(y)
    return X, y, w, np.array(g), txts


# ---- probabilities

BINS = (0, .5, .7, .8, .9, .95, 1.001)
ci = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]


def bootstrap(g, n=2000):
    rows = collections.defaultdict(list)
    for i, q in enumerate(g):
        rows[q].append(i)
    rows, rng = [np.array(v) for v in rows.values()], np.random.default_rng(0)
    return [np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))]) for _ in range(n)]


def ece(p, y):
    """-> (expected calibration error, Brier reliability, Brier resolution) over ten equal bins"""
    b = np.minimum((p * 10).astype(int), 9)
    n = np.bincount(b, minlength=10)
    said, right = np.bincount(b, p, 10) / np.maximum(n, 1), np.bincount(b, y, 10) / np.maximum(n, 1)
    return float((n * np.abs(said - right)).sum() / len(y)), float((n * (said - right) ** 2).sum() / len(y)), float((n * (right - y.mean()) ** 2).sum() / len(y))


def measure(p, y, g, draws, meta=None):
    p = np.clip(p, .01, .99)
    e, rel, res = ece(p, y)
    boot = [(ece(p[d], y[d])[0], float(np.mean((p[d] - y[d]) ** 2)), log_loss(y[d], p[d], labels=[False, True])) for d in draws]
    out = {"brier": round(float(np.mean((p - y) ** 2)), 4), "brier ci": ci([b[1] for b in boot]), "logloss": round(float(log_loss(y, p, labels=[False, True])), 4), "logloss ci": ci([b[2] for b in boot]),
           "reliability": round(rel, 4), "resolution": round(res, 4), "uncertainty": round(float(y.mean() * (1 - y.mean())), 4), "auc": round(float(roc_auc_score(y, p)), 4),
           "ece": round(e, 4), "ece ci": ci([b[0] for b in boot]), "table": []}
    if meta:
        for t in ("first third", "middle third", "last third"):
            m = np.array([x["position"] == t for x in meta])
            out[f"auc, {t}"] = round(float(roc_auc_score(y[m], p[m])), 4)
    for lo, hi in zip(BINS, BINS[1:]):
        m = (p >= lo - 1e-9) & (p < hi - 1e-9)
        if m.any():
            r = [y[d][m[d]].mean() for d in draws if m[d].any()]
            out["table"].append({"said": f"{lo:.0%}-{min(hi, 1):.0%}", "n": int(m.sum()), "questions": len(set(g[m])), "mean said": round(float(p[m].mean()), 3), "right": round(float(y[m].mean()), 3), "right ci": ci(r)})
    return out


def slices(p, y, g, meta):
    out = []
    for key in ("type", "position", "category", "text", "written"):
        for v in sorted({m[key] for m in meta}):
            i = np.array([n for n, m in enumerate(meta) if m[key] == v])
            draws = bootstrap(g[i], 1000)
            gap = ci([(p[i][d] - y[i][d]).mean() for d in draws])
            hi = p[i] >= .9
            out.append({"slice": v, "checks": len(i), "questions": len(set(g[i])), "mean said": round(float(p[i].mean()), 3), "right": round(float(y[i].mean()), 3),
                        "said minus right": round(float((p[i] - y[i]).mean()), 3), "ci": gap, "ece": round(ece(p[i], y[i])[0], 4), "off": gap[0] > 0 or gap[1] < 0,
                        "said 90%+: n, mean said, right": [int(hi.sum()), round(float(p[i][hi].mean()), 3) if hi.any() else None, round(float(y[i][hi].mean()), 3) if hi.any() else None]})
    return out


def show(name, m):
    print(f"{name:38} brier {m['brier']:.4f} (rel {m['reliability']:.4f} res {m['resolution']:.4f}) logloss {m['logloss']:.4f} auc {m['auc']:.4f} "
          + " ".join(f"{m[k]:.3f}" for k in m if k.startswith("auc,")) + f" ece {m['ece']:.4f} {m['ece ci']}")


def fold_models(make, X, y, w, g, F):
    """five models, the f-th never saw fold f's questions; [5] saw every unlocked question"""
    f = np.array([F.get(q, -1) for q in g])
    assert not set(g) & locked()
    return [make().fit(X[f != k], y[f != k], w[f != k]) for k in range(6)]


def oof(make, X, y, g, F):
    f, q = np.array([F[x] for x in g]), np.zeros(len(y))
    for k in range(5):
        q[f == k] = make().fit(X[f != k], y[f != k], np.ones((f != k).sum()))(X[f == k])
    return q


def probs():
    items = data()
    F = folds(items)
    X, y, g, meta = table([x for x in items if x[0] not in locked()])
    draws = bootstrap(g, 1000)
    print(len(y), "checks on", len(set(g)), "questions (locked ones left out)")
    preds = {name: oof(make, X, y, g, F) for name, make in MODELS.items()}
    preds["no stated confidence at all (trees)"] = oof(NOSELF_MODEL, X, y, g, F)
    out = {"checks": len(y), "questions": len(set(g)), "right": round(float(y.mean()), 3), "models": {}}
    for name, q in preds.items():
        out["models"][name] = measure(q, y, g, draws, meta); show(name, out["models"][name])
    out["chosen"] = chosen = min(MODELS, key=lambda k: out["models"][k]["logloss"])
    ll = lambda q, d: log_loss(y[d], np.clip(q[d], .01, .99), labels=[False, True])
    out["logloss difference ci"] = {f"{a} minus {b}": ci([ll(preds[a], d) - ll(preds[b], d) for d in draws]) for a, b in
                                    ((chosen, "current model (19 numbers)"), (chosen, "stated confidence, as is"), ("boosted trees", "no stated confidence at all (trees)"))}
    print("chosen:", chosen, out["logloss difference ci"])
    out["slices"] = slices(preds[chosen], y, g, meta)
    (C.HERE / "confidence.json").write_text(json.dumps(out, indent=1))


# ---- in points

THR = (.3, .4, .5, .6, .65, .7, .75, .8, .84, .86, .88, .9, .92, .94, .96, .98)
WORDS = tuple(range(4, 71, 3))
BARS, OVERS = (.7, .8, .86, .9, .92, .94), (.45, .6, .75)
CUR_RULE = "current player's rule"
ORACLE = "oracle: first moment the guess is right"


def tossups(vids, M, keep=lambda q: True):
    """-> [{v, q, id, pass: {name: (plan, heard, moments, X)}}]"""
    out = []
    for v in vids:
        for q in N.QS(v):
            i = qid(v, q["n"])
            if not keep(i):
                continue
            ps = {}
            for name, *_ in B.passes(q):
                if (k := f"{q['n']}|{name}") in M[v]:
                    plan, heard = M[v][k]
                    ms = E.moments(plan, heard)
                    ps[name] = (plan, heard, ms, np.array([rich(plan, txt, t) for t, txt in ms], float) if ms else None)
            if ps:      # a tossup with no recorded checks cannot be replayed under any rule
                out.append({"v": v, "q": q, "id": i, "pass": ps})
    return out


def duration(q):
    if q["end"]:
        return q["end"] - q["start"]
    r = q.get("reread") or {}
    return r["end"] - r["start"] if r.get("end") else None


def result(T, buzzes):
    """buzzes = {pass: (time or None, right?)} -> the numbers for one tossup"""
    q = T["q"]
    res = {name: {"buzz": {"t": t} if t is not None else None, "ok": ok} for name, (t, ok) in ((n, buzzes.get(n, (None, False))) for n, *_ in B.passes(q))}
    us, them, label = B.outcome(q, res)
    t, ok = buzzes.get("first", (None, False))
    r = None
    if t is not None:
        dur = duration(q) or T["pass"]["first"][1][-1][0]
        r = t / dur if t < dur else 1 + t - dur
    return {"id": T["id"], "v": T["v"], "for": us, "against": them, "wrong int": label == "bot wrong interrupt", "buzzed": t is not None, "right": bool(ok), "pos": r,
            "exp": float((OPP[:, 0] > r).mean() * ok) if r is not None else 0.0}


def threshold_buzz(passes, scores, thr, oracle=False):
    """pure rule: interrupt at the first moment score >= thr; after a finished short-answer question there is nothing to lose, so answer; else answer at the end.
    thr may be a function of the words so far"""
    out = {}
    for name, (plan, heard, ms, _) in passes.items():
        for i, (t, txt) in enumerate(ms):
            ok = E.answer(plan, t, True)
            if oracle:
                hit = ok
            else:
                done = P.over(txt) and t <= heard[-1][0] + .7
                hit = done or (t <= heard[-1][0] and P.really(txt) and scores[name][i] >= (thr(txt) if callable(thr) else thr))
            if hit:
                out[name] = (t, ok); break
        else:
            if not oracle and ms:
                t = heard[-1][0] + .7
                out[name] = (t, E.answer(plan, t, True))
    return out


def player_buzz(passes, model, bar, over, gold):
    """the real player.Player with `model` in its early slot -> {pass: (time, right?)}"""
    out = {}
    for name, (plan, heard, _, _) in passes.items():
        plan = [dict(c, quick=bool(c.get("quick"))) for c in plan]
        pl = P.Player(model, E.WIN, True, bar=bar)
        pl.over = over
        ev = sorted([(h[0], 0, h[1]) for h in heard] + [(c["t"] + c["lat"], 1, c) for c in plan], key=lambda e: e[:2])
        end = ev[-1][0] + 3
        for i, (t, kind, x) in enumerate(ev):
            pl.hear(t, x) if kind == 0 else pl.result(t, x)
            nxt = ev[i + 1][0] if i + 1 < len(ev) else end
            while not pl.buzz and t + .01 < nxt:
                t += .01; pl.tick(t)
            if pl.buzz:
                break
        b = pl.buzz
        if not b:
            continue
        if b["why"] == "heard choice":
            ok = b["sure"]["a"] == gold
        elif b["sure"]:
            ok = bool(b["sure"]["ok"])
        else:
            ok = E.answer(plan, b["t"], True)
        out[name] = (b["t"], ok)
    return out


def cached(model, seen={}):
    """the bar sweep asks the same model about the same moments again and again"""
    def f(X):
        k = (id(model), tuple(X[0]))
        if k not in seen:
            seen[k] = model(X)[0]
        return [seen[k]]
    f.keep = model
    return f


def buzz_models(items):
    """"buzz now" models trained on the moments of every unlocked tossup -> {name: five fold models + one on all}, the folds, the moments"""
    F = folds(items)
    X, y, w, g, txts = moments([x for x in items if x[0] not in locked()])
    print(len(y), "training moments", flush=True)
    return {name: fold_models(make, X, y, w, g, F) for name, make in MODELS.items()}, F, (X, y, w, g, txts)


def derived(models, F, train):
    """the bar from the scoring. Buzz now is worth 4p - (1-p)(4 + 4c), c = how often the humans convert after a wrong interrupt. Waiting: with chance h(x) a human
    buzzes in the next tenth of the question (and is right with chance a), else p moves as it did on the training tossups. Solved backwards from the end"""
    X, y, w, g, txts = train
    f = np.array([F[q] for q in g])
    p = np.zeros(len(y))
    for k in range(5):
        p[f == k] = models[k](X[f == k])
    length = collections.defaultdict(dict)
    for q, t in zip(g, txts):
        length[B.is_mc(t)][q] = max(length[B.is_mc(t)].get(q, 0), len(t.split()))
    typical = {k: float(np.mean(list(v.values()))) for k, v in length.items()}       # the live player does not know how long this question is

    def where(txt):
        return min(9, int(10 * len(txt.split()) / typical[B.is_mc(txt)]))
    paths = collections.defaultdict(dict)
    for q, t, v in zip(g, txts, p):
        paths[q][where(t)] = min(19, int(v * 20))
    T = np.full((10, 20, 20), 1e-9) + .5 * np.eye(20)        # a little weight on "stays where it is", for empty cells
    for path in paths.values():
        last = path[min(path)]
        for x in range(min(path), 10):
            new = path.get(x + 1, last)
            T[x, last, new] += 1; last = new
    T /= T.sum(2, keepdims=True)
    mid = (np.arange(20) + .5) / 20
    x_o, right_o = np.where(OPP[:, 0] >= 1, 10, (OPP[:, 0] * 10).astype(int)), OPP[:, 1]
    c = float(right_o.mean())
    V = 4 * mid - 4 * c * (1 - mid)                           # after the end a wrong answer costs nothing: the humans had that chance anyway
    bars, hz, fine = [0.0] * 10, [], np.linspace(0, 1, 1001)
    for x in range(9, -1, -1):
        h = float((x_o == x).sum() / max(1, (x_o >= x).sum()))
        a = float(right_o[x_o == x].mean()) if (x_o == x).any() else c
        end = T[x] @ mid
        wait = h * (-4 * a + (1 - a) * (4 + 4 * end)) + (1 - h) * (T[x] @ V)
        ok = 4 * fine - (1 - fine) * (4 + 4 * c) >= np.interp(fine, mid, wait)
        bars[x] = float(fine[ok][0]) if ok.any() else 1.0
        V = np.maximum(4 * mid - (1 - mid) * (4 + 4 * c), wait)
        hz.append(round(h, 3))
    info = {"bar by tenth of the question": [round(b, 3) for b in bars], "break even if waiting were worth nothing": round((4 + 4 * c) / (8 + 4 * c), 3), "rebound converted": round(c, 3),
            "human buzzes in each tenth, of those still waiting": hz[::-1], "typical words": {("multiple choice" if k else "short answer"): round(v, 1) for k, v in typical.items()}}
    return (lambda txt: bars[where(txt)]), info


SLOT = ("current model (19 numbers)", "logistic, features x multiple choice", "boosted trees", "neural net (16)", "neural net (32,16)")


def rules(models, chosen, curve, shipped):
    """-> {rule: (settings to choose from, (tossup, model index, setting) -> buzzes)}"""
    memo, wrapped, live = {}, {}, cached(shipped)

    def scored(name, k, T, thr):
        key = (name, k, id(T))
        if key not in memo:
            memo[key] = {n: models[name][k](p[3]) if p[3] is not None else [] for n, p in T["pass"].items()}
        return threshold_buzz(T["pass"], memo[key], thr)

    def words(T, k, n):
        return threshold_buzz(T["pass"], {name: [len(txt.split()) for _, txt in p[2]] for name, p in T["pass"].items()}, n)
    R = {ORACLE: ((None,), lambda T, k, s: threshold_buzz(T["pass"], {}, 0, oracle=True)),
         "wait for the whole question": ((None,), lambda T, k, s: words(T, k, 10 ** 6)),
         "buzz after word k": (WORDS, words)}
    for name in MODELS:
        R[f"threshold on: {name}"] = (THR, lambda T, k, s, name=name: scored(name, k, T, s))
    R[CUR_RULE] = ((None,), lambda T, k, s: player_buzz(T["pass"], live, P.BARS[E.WIN], P.OVER, T["q"]["gold"][0]))
    for name in SLOT:
        def slot(T, k, s, name=name):
            if (name, k) not in wrapped:
                wrapped[name, k] = cached(models[name][k])
            return player_buzz(T["pass"], wrapped[name, k], s[0], s[1], T["q"]["gold"][0])
        R[f"player with: {name}"] = (tuple((a, b) for a in BARS for b in OVERS), slot)
    R[f"derived bar on: {chosen}"] = ((None,), lambda T, k, s: scored(chosen, k, T, curve))
    return R


def pick(settings, nets):
    """the setting with the most points, averaged with its neighbours so that one lucky value does not win"""
    def near(i):
        s = settings[i]
        if isinstance(s, tuple):
            return [j for j, o in enumerate(settings) if o[1] == s[1] and abs(BARS.index(o[0]) - BARS.index(s[0])) <= 1]
        return [j for j in range(len(settings)) if abs(j - i) <= 1]
    return max(range(len(settings)), key=lambda i: (np.mean([nets[j] for j in near(i)]), nets[i], i))


def evaluate(R, T, F):
    """every rule out of fold on unlocked tossups -> per-tossup results, and the setting chosen from all of them"""
    per, chosen = {}, {}
    f = np.array([F[t["id"]] for t in T])
    for name, (settings, run) in R.items():
        rows = [[result(t, run(t, F[t["id"]], s)) for t in T] for s in settings]
        net = np.array([[r["for"] - r["against"] for r in col] for col in rows])
        use = [pick(settings, net[:, f != k].sum(1)) for k in range(5)]
        per[name] = [rows[use[F[t["id"]]]][i] for i, t in enumerate(T)]
        chosen[name] = settings[pick(settings, net.sum(1))]
        print(f"  {name}: {chosen[name]}", flush=True)
    return per, chosen


def metrics(rows):
    pts = [r["for"] - r["against"] for r in rows]
    bz = [r for r in rows if r["buzzed"]]
    return {"tossups": len(rows), "for": sum(r["for"] for r in rows), "against": sum(r["against"] for r in rows), "points per tossup": round(float(np.mean(pts)), 3),
            "buzz rate": round(len(bz) / len(rows), 3), "buzz precision": round(float(np.mean([r["right"] for r in bz])), 3) if bz else None,
            "mean buzz position": round(float(np.mean([r["pos"] for r in bz])), 3) if bz else None, "wrong interrupts": sum(r["wrong int"] for r in rows),
            "expected wins": round(float(np.mean([r["exp"] for r in rows])), 3)}


def ladder(per, title):
    ids = [r["id"] for r in per[CUR_RULE]]
    draws = bootstrap(ids, 3000)
    V = {name: {"points": np.array([r["for"] - r["against"] for r in rows], float), "expected wins": np.array([r["exp"] for r in rows]),
                "buzzed": np.array([r["buzzed"] for r in rows], float), "right": np.array([r["buzzed"] and r["right"] for r in rows], float),
                "wrong": np.array([r["wrong int"] for r in rows], float)} for name, rows in per.items()}
    top = metrics(per[ORACLE])
    out = {}
    print(f"\n{title}: {len(ids)} tossups, {len(set(ids))} questions")
    for name, rows in per.items():
        m = metrics(rows)
        m["share of oracle points"] = round(m["points per tossup"] / top["points per tossup"], 3)
        m["share of oracle expected wins"] = round(m["expected wins"] / top["expected wins"], 3)
        a, b = V[name], V[CUR_RULE]
        prec = lambda v, d: v["right"][d].sum() / max(1, v["buzzed"][d].sum())
        m["minus current rule, 95% interval"] = {"points per tossup": ci([(a["points"] - b["points"])[d].mean() for d in draws]), "expected wins": ci([(a["expected wins"] - b["expected wins"])[d].mean() for d in draws]),
                                                "buzz precision": ci([prec(a, d) - prec(b, d) for d in draws]), "wrong interrupts": ci([(a["wrong"] - b["wrong"])[d].sum() for d in draws])}
        out[name] = m
        d = m["minus current rule, 95% interval"]["points per tossup"]
        print(f"{name:58} {m['for']:4}-{m['against']:<4} {m['points per tossup']:+.3f} [{d[0]:+.2f},{d[1]:+.2f}] oracle {m['share of oracle points']:.2f} prec {m['buzz precision']} rate {m['buzz rate']} pos {m['mean buzz position']} wi {m['wrong interrupts']:2} expwin {m['expected wins']}")
    return out


def risk_coverage(models, items, F):
    """share of unlocked questions the model would interrupt on, against how often it would be right, out of fold"""
    seen = {name: [] for name in ("stated confidence, as is", "logistic, features x multiple choice", "boosted trees", "neural net (16)")}
    for q, src, plan, heard in items:
        ms = [(t, x) for t, x in E.moments(plan, heard) if t <= heard[-1][0] and P.really(x) and not P.over(x)]
        if q in locked() or not ms:
            continue
        X = np.array([rich(plan, x, t) for t, x in ms], float)
        for name in seen:
            seen[name].append((models[name][F[q]](X), [E.answer(plan, t, True) for t, _ in ms]))
    out = {}
    for name, L in seen.items():
        out[name] = []
        for thr in THR:
            got = [ok[int(np.argmax(s >= thr))] for s, ok in L if (s >= thr).any()]
            out[name].append({"bar": thr, "coverage": round(len(got) / len(L), 3), "precision": round(float(np.mean(got)), 3) if got else None})
    return out


def setup():
    E.WIN, E.RUN = 1.5, .5
    items = data()
    models, F, train = buzz_models(items)
    chosen = json.loads((C.HERE / "confidence.json").read_text())["chosen"]
    curve, info = derived(models[chosen], F, train)
    print("derived bar", info, flush=True)
    shipped = P.load(E.WIN)
    R = rules(models, chosen, curve, lambda X: shipped(np.asarray(X, float)[:, :19]))
    return items, models, F, chosen, info, R


def points():
    items, models, F, _, info, R = setup()
    T = tossups(MATCHES, {v: E.match(v) for v in MATCHES}, lambda q: q not in locked())
    per, settings = evaluate(R, T, F)
    out = {"derived bar": info, "settings": settings, "14 matches, unlocked": ladder(per, "14 matches, unlocked questions, out of fold"),
           "ten NSBA games, unlocked": ladder({k: [r for r in v if r["v"] in TEN] for k, v in per.items()}, "ten NSBA games only"),
           "risk coverage": risk_coverage(models, items, F)}
    (C.HERE / "confidence_points.json").write_text(json.dumps(out, indent=1))


# ---- once


def nationals_matches(extra):
    """the recorded ticks as checks. A tick has no ruling of its own: judged by the letter, the gold words, or the ruling on the same answer elsewhere; `extra` holds the rest"""
    res = json.loads((C.HERE / f"vods/{NATS}.odds-sonnet-play1.5.results.json").read_text())
    same = lambda a: re.sub(r"[^a-z0-9]", "", str(a).lower())
    M, unknown = {}, []
    for q in N.QS(NATS):
        gold = same(re.sub(r"^[WXYZ]\)\s*|\(.*?\)|\[.*?\]", "", q["gold"]))
        ruled = {same(x["buzz"]["guess"]): x["ok"] for x in res.get(str(q["n"]), {}).values() if x.get("buzz") and "ok" in x}
        for name, x in res.get(str(q["n"]), {}).items():
            heard, plan = x["heard"], []
            for c in x["ticks"]:
                if "guess" not in c or "p" not in c:
                    continue
                a = str(c["guess"])
                text = next((h[1] for h in reversed(heard) if h[0] <= c["sent"] + .02), "")
                letter = P.letter(a) if q["mc"] else None
                ok = letter == q["gold"][0] if letter else True if same(a) == gold else ruled.get(same(a), extra.get(f"{q['n']}|{a}"))
                if ok is None:
                    unknown.append((q["n"], a, q["gold"]))
                plan.append({"t": c["sent"], "lat": c["t"] - c["sent"], "heard": text, "a": a, "p": c["p"], "quick": c["quick"], "ok": bool(ok)})
            M[f"{q['n']}|{name}"] = (sorted(plan, key=lambda c: (c["t"], not c["quick"])), heard)
    return M, unknown


def ruled():
    f = C.HERE / "confidence_nationals_ruled.json"
    return json.loads(f.read_text()) if f.exists() else {}


def unruled():
    for n, a, gold in sorted(set(nationals_matches(ruled())[1])):
        print(f"{n}|{a}    gold: {gold}")


def final():
    nm, unknown = nationals_matches(ruled())
    assert not unknown, "rule the nationals answers first: python3 confidence.py unruled"
    items, models, F, chosen, info, R = setup()
    L = locked()
    saved = json.loads((C.HERE / "confidence_points.json").read_text())["settings"]
    saved = {k: tuple(v) if isinstance(v, list) else v for k, v in saved.items()}

    # the probabilities, on questions nothing has been fitted on
    Xt, yt, _, _ = table([x for x in items if x[0] not in L])
    X, y, g, meta = table([x for x in items if x[0] in L])
    draws = bootstrap(g)
    out = {"checks": len(y), "questions": len(set(g)), "right": round(float(y.mean()), 3), "chosen": chosen, "probability": {}}
    preds = {}
    print(f"LOCKED: {len(y)} checks on {len(set(g))} questions")
    for name, make in (MODELS | {"no stated confidence at all (trees)": NOSELF_MODEL}).items():
        preds[name] = make().fit(Xt, yt, np.ones(len(yt)))(X)
        out["probability"][name] = measure(preds[name], y, g, draws, meta); show(name, out["probability"][name])
    for name in ("stated confidence, as is", chosen):
        print(name, [(b["said"], b["n"], b["mean said"], b["right"], b["right ci"]) for b in out["probability"][name]["table"]])
    out["slices"] = slices(preds[chosen], y, g, meta)
    out["slices, stated"] = slices(preds["stated confidence, as is"], y, g, meta)
    for s in out["slices"]:
        print(f"    {s['slice']:28} {s['checks']:5} checks {s['questions']:4} q  said {s['mean said']:.3f} right {s['right']:.3f} {s['ci']} {'OFF' if s['off'] else ''} 90+ {s['said 90%+: n, mean said, right']}")
    lm = moments([x for x in items if x[0] in L])
    out["buzz-now probability, locked moments"] = {}
    for name in ("stated confidence, as is", "current model (19 numbers)", chosen):
        m = out["buzz-now probability, locked moments"][name] = measure(models[name][5](lm[0]), lm[1], lm[3], bootstrap(lm[3], 500))
        show("buzz-now: " + name, m)

    # the points: locked tossups with the model trained on all unlocked questions and the setting chosen on them
    at = lambda T: {name: [result(t, run(t, 5, saved[name])) for t in T] for name, (_, run) in R.items()}
    lockT = at(tossups(MATCHES, {v: E.match(v) for v in MATCHES}, lambda q: q in L))
    out["locked tossups, 14 matches"] = ladder(lockT, "LOCKED tossups of the 14 matches")
    per, _ = evaluate(R, tossups(TEN, {v: E.match(v) for v in TEN}, lambda q: q not in L), F)
    out["ten NSBA games, every tossup"] = ladder({k: per[k] + [r for r in lockT[k] if r["v"] in TEN] for k in R}, "ten NSBA games, every tossup (unlocked out of fold + locked)")
    out["nationals 2019"] = ladder(at(tossups([NATS], {NATS: nm})), "2019 nationals replay")
    (C.HERE / "confidence_final.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"split": split, "probs": probs, "points": points, "unruled": unruled, "final": final}[CMD]()
