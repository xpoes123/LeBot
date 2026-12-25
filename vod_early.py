"""Buzz first, answer after. A small local model predicts "if I buzz NOW, will Sonnet's answer be right inside the window?", counting checks in flight and the words
the reader still says after the buzz. It sees only what is known at that moment (checks already back, words heard); no extra call, no wait.
Trained on ISOBowl + SSB tossups and the four recorded matches (each left out when scored); the bar is picked on those matches; NSBA season 1 is the untouched test.
  python3 vod_early.py [window seconds] [seconds the reader runs on] [thinking|quick|both]
quick = answer-only Sonnet (vod_terse.py); its delays are scaled to the conditions of the older recordings (SCALE)."""
import json, re, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import vod_bench as B
import vod_cuts as C
import vod_nsba as N
import vod_odds as O
from vod_dense import HEAD

WIN, RUN = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5, float(sys.argv[2]) if len(sys.argv) > 2 else .5
STREAM = sys.argv[3] if len(sys.argv) > 3 else "both"
FOUR = ("8tAr9lY8zuk", "6PeJtR8a22I", "pzFvU09-qNQ", "xBDoz923OHg")
NSBA = ("7V2sxvkgr4Y", "L54LJ48LI54", "PG1B47M-ZJ0")
LV = Path.home() / "data/lebot/levels"
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
ASKS = re.compile(r"(?i)\b(what|which|who|how|where|when|identify|order|name|evaluate|find|rank)\b")


def scale():
    """recorded delay / delay of the same thinking calls repeated next to the quick ones"""
    rec = {}
    for v in FOUR + NSBA:
        for p in json.load(open(N.F(v, "odds-flux"))).values():
            rec |= {c["heard"]: c["lat"] for c in p if "lat" in c}
    r = [(rec[c["heard"]], c["lat"]) for w, _, c in json.load(open(C.HERE / "vods/quick.json")) if w == "sonnet now" and c["heard"] in rec and "lat" in c]
    return float(np.median([a for a, _ in r]) / np.median([b for _, b in r]))


def merge(think, quick):
    """one list; at the same moment the thinking answer comes last, so it wins once it is back"""
    q = [{**c, "lat": c["lat"] * SCALE, "quick": True} for c in quick if "lat" in c]
    return good({"thinking": think, "quick": q, "both": q + think}[STREAM])


def good(plan):
    return sorted((c for c in plan if "ok" in c and "lat" in c), key=lambda c: c["t"])


def answer(plan, t):
    """right or not, if the buzz goes in at t"""
    have = [c for c in plan if c["t"] <= t + RUN and c["t"] + c["lat"] <= t + WIN]
    return bool(have and have[-1]["ok"])


def feats(plan, txt, t):
    back = [c for c in plan if c["t"] + c["lat"] <= t]
    a = back[-1] if back else None
    q = HEAD.sub("", txt).strip()
    w, mc = q.split(), B.is_mc(txt)
    m = list(ASKS.finditer(q))
    same = 0
    for c in reversed(back):
        if norm(c["a"])[:12] != norm(a["a"])[:12]:
            break
        same += 1
    k, f = next((c for c in reversed(back) if not c.get("quick")), None), next((c for c in reversed(back) if c.get("quick")), None)
    choices = next((i for i in (3, 2, 1, 0) if mc and C.choice_at(txt, i) is not None), -1) + 1
    return [a["p"] if a else 0, max((c["p"] for c in back), default=0), same, back[-2]["p"] if len(back) > 1 else 0, len(back),
            t - a["t"] if a else 5, len(w), len(q[m[-1].start():].split()) if m else 0, len(m), txt.rstrip().endswith("?"), bool(mc), choices,
            bool(re.search(r"(?i)identify all|order the|rank", q)), len(re.findall(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b", q)),
            len(w) - len(HEAD.sub("", a["heard"]).split()) if a else len(w), bool(a and re.fullmatch(r"[WXYZ]", str(a["a"]).strip())),
            k["p"] if k else 0, f["p"] if f else 0, bool(k and f and norm(k["a"])[:12] == norm(f["a"])[:12])]


def moments(plan, heard):
    """every moment something changes: new words, or a check comes back"""
    ts = sorted({h[0] for h in heard} | {c["t"] + c["lat"] for c in plan})
    out, i, txt = [], -1, ""
    for t in ts:
        while i + 1 < len(heard) and heard[i + 1][0] <= t:
            i += 1; txt = heard[i][1]
        if O.started(txt):
            out.append((t, txt))
    return out


def rows(items):
    X, y, g = [], [], []
    for k, (plan, heard) in enumerate(items):
        end = heard[-1][0] + .5
        for t, txt in moments(plan, heard):
            if t <= end:
                X.append(feats(plan, txt, t)); y.append(answer(plan, t)); g.append(k)
    n = np.bincount(g, minlength=len(items))
    return np.array(X, float), np.array(y), 1 / n[np.array(g)]


def text_sets():
    out = []
    for f in ("iso", "ssb"):
        T = json.loads((LV / f"{f}-terse.json").read_text())
        for k, p in json.loads((LV / f"{f}.json").read_text()).items():
            p = merge(p, T[k])
            if p:
                out.append((p, [[c["t"], c["heard"]] for c in p]))
    return out


def match(v):
    P, H, T = (json.load(open(N.F(v, k))) for k in ("odds-flux", "flux", "odds-terse"))
    P = {k: merge(P[k], T[k]) for k in T}
    if v in FOUR:                 # recorded without the re-readings
        P, H = {f"{k}|first": x for k, x in P.items()}, {f"{k}|first": x for k, x in H.items()}
    return {k: (good(P[k]), H[k]) for k in H if P.get(k)}


SCALE = scale()


class Model:
    def __init__(self, items):
        X, y, w = rows(items)
        self.m = [make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)).fit(X, y, logisticregression__sample_weight=w),
                  HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=120, min_samples_leaf=60, l2_regularization=5, random_state=0).fit(X, y, sample_weight=w)]

    def __call__(self, X):
        return np.mean([m.predict_proba(np.array(X, float))[:, 1] for m in self.m], 0)


QSURE = .92        # how sure the quick stream must be to buzz on its own word (2 = never)


def play(plan, heard, model, bar, sure=.92):
    """-> (time, right?, why). bar None: today's rule (Sonnet itself says it is sure)"""
    k, why = N.end_time(heard)
    t = min([c["t"] + c["lat"] for c in plan if c["p"] >= (QSURE if c.get("quick") else sure)], default=1e9)
    if t < k:
        k, why = t, "sure"
    if bar is not None:
        ms = [(t, x) for t, x in moments(plan, heard) if t < k]
        if ms:
            p = model([feats(plan, x, t) for t, x in ms])
            hit = np.nonzero(p >= bar)[0]
            if len(hit):
                k, why = ms[hit[0]][0], "early"
    if k > 1e8:
        return None, False, why
    if why == "sure":
        return k, bool(next(c for c in plan if c["t"] + c["lat"] == k)["ok"]), why
    return k, answer(plan, k), why


def score(vs, models, bar, shift=0.0):
    pts, labs, log = [], [], []
    for v in vs:
        M, s = match(v), [0, 0]
        cuts = json.load(open(N.F(v, "cuts"))) if v in FOUR else None
        for q in N.QS(v):
            q = json.loads(json.dumps(q))
            for b in q["buzzes"]:
                b[0] += shift
            res = {}
            for name, *_ in B.passes(q):
                key = f"{q['n']}|{name}"
                if name == "reread" and cuts:
                    c = cuts[str(q["n"])][5]
                    res[name] = {"buzz": {"t": c["t"]} if c and c["t"] else None, "ok": bool(c and c["ok"])}
                    continue
                t, ok, why = play(*M[key], models[v], bar) if key in M else (None, False, "none")
                res[name] = {"buzz": {"t": t} if t is not None else None, "ok": ok}
                if name == "first":
                    first = (t, ok, why)
            a, b, lab = B.outcome(q, res)
            s[0] += a; s[1] += b; labs.append(lab); log.append((v, q["n"], *first, lab, a - b, q["gold"][:30]))
        pts.append(tuple(s))
    return pts, labs, log


if __name__ == "__main__":
    base, four = text_sets(), {v: match(v) for v in FOUR}
    items = lambda skip=None: base + [x for v in FOUR if v != skip for x in four[v].values()]
    models = {v: Model(items(v)) for v in FOUR}
    full = Model(items())
    models |= {v: full for v in NSBA}
    print(f"{STREAM} (delay scale {SCALE:.2f}), window {WIN} s, reader runs on {RUN} s, trained on {len(items())} tossups")
    bars = (None, .92, .9, .88, .86, .84, .82, .8, .78, .75, .7)
    show = lambda p, l: f"{sum(a for a, _ in p):4}-{sum(b for _, b in p):<4} net {sum(a - b for a, b in p):+4}  won {sum(O.won(x) for x in l):3}  wrong interrupts {l.count('bot wrong interrupt'):2}"
    tab = {}
    for QSURE in ((.92,) if STREAM == "thinking" else (.92, .95, .97, 2)):
        for b in bars:
            p, l, _ = score(FOUR, models, b); tab[QSURE, b] = sum(x - y for x, y in p)
        print(f"   four matches (each left out), quick alone at {QSURE}: net by bar", {b or "off": tab[QSURE, b] for b in bars})
    smooth = lambda k: tab[k] if k[1] is None else np.mean([tab[k[0], c] for c in bars[1:] if abs(c - k[1]) < .025])      # not one lucky bar
    QSURE, best = max(tab, key=smooth)
    p, l, _ = score(FOUR, models, best); print("   picked:", show(p, l), p)
    print("picked on those matches: quick alone at", QSURE, "early bar", best, "\n\nNSBA season 1, untouched:")
    for sh in (0, -.3, .3):
        for b in dict.fromkeys((None, best)):
            p, l, _ = score(NSBA, models, b, sh); print(f"   humans {sh:+.1f} s, bar {b or 'off'}: {show(p, l)}   {p}")
    print("   (all bars, for information only)", {b or "off": sum(x - y for x, y in score(NSBA, models, b)[0]) for b in bars})
    A, Z = score(NSBA, models, None)[2], score(NSBA, models, best)[2]
    e = [z for z in Z + score(FOUR, models, best)[2] if z[4] == "early"]
    print(f"early buzzes: {len(e)}, right {sum(z[3] for z in e)}")
    for a, z in zip(A, Z):
        if a[6] != z[6]:
            print("  changed", z[0], z[1], "| was", a[2:7], "| now", z[2:])
