"""Buzz first, answer after. A small local model predicts "if I buzz NOW, will Sonnet's answer be right inside the window?", counting checks in flight and the words
the reader still says after the buzz. It sees only what is known at that moment (checks already back, words heard); no extra call, no wait.
Trained on ISOBowl + SSB tossups and the four recorded matches (each left out when scored); the bar is picked on those matches; NSBA season 1 is the untouched test.
  python3 vod_early.py [window seconds] [seconds the reader runs on] [thinking|quick|both]
quick = Opus 5 without thinking (vod_opus5.py) or answer-only Sonnet (vod_terse.py). Delays are the real API's."""
import json, os, re, sys, zlib
from pathlib import Path
import numpy as np
import vod_bench as B
import vod_cuts as C
import vod_nsba as N
import vod_odds as O
from vod_dense import HEAD
from player import ASKS, newest, really, steady, ONEWORD, one_way, as_choice, fits, Early, feats, letter, named_choice, over

WIN, RUN = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5, float(sys.argv[2]) if len(sys.argv) > 2 else .5
STREAM = sys.argv[3] if len(sys.argv) > 3 else "both"
FOUR = ("8tAr9lY8zuk", "6PeJtR8a22I", "pzFvU09-qNQ", "xBDoz923OHg")
NSBA = ("7V2sxvkgr4Y", "L54LJ48LI54", "PG1B47M-ZJ0")
LV = Path.home() / "data/lebot/levels"


API = json.load(open(C.HERE / "vods/api_latency.json"))      # real delays from the test copy (vod_latency.py), sorted
FAST = os.environ.get("FAST", "ot")      # streams: o = Opus 5 without thinking (vod_opus5.py), s = answer-only Sonnet, t = thinking Sonnet
SQSURE = .95
DENSE = os.environ.get("DENSE", "0") == "1"      # Opus 5 at every new word instead of every 0.7 s: no gain, twice the cost
_Q = np.linspace(0, 1, 101)


def recorded():
    """claude -p delays were shorter than the API's: map each recorded thinking delay to the same rank in the real ones. Separately for recorded audio and text sets."""
    a = [c["lat"] for v in FOUR + NSBA for p in json.load(open(N.F(v, "odds-flux"))).values() for c in p if "lat" in c]
    t = [c["lat"] for f in ("iso", "ssb") for p in json.loads((LV / f"{f}.json").read_text()).values() for c in p if "lat" in c]
    return {False: np.quantile(a, _Q), True: np.quantile(t, _Q)}


def real(c):
    return float(np.interp(c["lat"], REC["k" in c], np.quantile(API["think"], _Q)))


def draw(c, kind):
    return API[kind][zlib.crc32((kind + c["heard"]).encode()) % len(API[kind])]


def merge(think, quick):
    """one list; at the same moment the thinking answer comes last, so it wins once it is back"""
    q = []
    if "o" in FAST:
        q += [{**c, **c["o"], "lat": draw(c, "opus5"), "quick": True} for c in quick if "ok" in c.get("o", {}) and (DENSE or "dense" not in c)]
    if "s" in FAST:              # with Opus next to it this one counts as a second slow opinion
        q += [{**c, **(c.get("x") or {}), "lat": draw(c, "quick"), "quick": "o" not in FAST, "sq": True} for c in quick if "lat" in c]
    k = [{**c, "lat": real(c)} for c in think if "lat" in c] if "t" in FAST else []
    return good(q + k)


def good(plan):
    return sorted((c for c in plan if "ok" in c and "lat" in c), key=lambda c: c["t"])


PICK = float(os.environ.get("PICK", 0))          # answer with an older check if it is this much surer than the newest (0 = always the newest)
ASKED = os.environ.get("ASKED", "1") == "1"      # nothing buzzes before the words ask something
LASTP = float(os.environ.get("LASTP", 0))        # how sure the newest check must be for the last-item rule


def answer(plan, t, pick=False):
    """right or not, if the buzz goes in at t"""
    have = [c for c in plan if c["t"] <= t + RUN and c["t"] + c["lat"] <= t + WIN]
    if PICK and have:
        best = max(have[-6:], key=lambda c: c["p"])
        return bool((best if best["p"] >= have[-1]["p"] + PICK else have[-1])["ok"])
    return bool(have and (newest(have) if pick else have[-1])["ok"])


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


REC = recorded()


def Model(items):
    import vod_brain
    return vod_brain.make(items)


STEADY = True
QSURE = .92        # how sure the quick stream must be to buzz on its own word (2 = never)


QBAR = float(os.environ.get("QBAR", .6))      # early bar once the words end in a "?": no interrupt penalty any more
MATCH, WORDS = .6, False       # knowledge needed to buzz on hearing the known choice (2 = never); may an answer in words buzz a multiple choice question on its own?


def heard_choice(plan, heard, mark):
    """-> (time, letter) of the first moment the words of a choice match the newest answer given in words"""
    i, txt = -1, ""
    for t in sorted({h[0] for h in heard} | {c["t"] + c["lat"] for c in plan}):
        while i + 1 < len(heard) and heard[i + 1][0] <= t:
            i += 1; txt = heard[i][1]
        if C.choice_at(txt, 0) is None or not B.is_mc(txt):
            continue
        a = next((c for c in reversed(plan) if c["t"] + c["lat"] <= t and not letter(c["a"]) and c["p"] >= mark), None)
        x = a and named_choice(a["a"], txt)
        if x:
            return t, x
    return 1e9, None


SECOND = float(os.environ.get("SECOND", 2))       # buzz at this lower confidence when the most similar old questions have the same answer (2 = never)
SHARE = float(os.environ.get("SHARE", .05))      # ... and they carry at least this share of the likeness


ONEWORD = float(os.environ.get("ONEWORD", ONEWORD))


FITS = os.environ.get("FITS", "1") == "1"         # buzz on an answer worded like the first choice


def second_opinion(c, _seen={}, _ix=[]):
    import player
    if not _ix:
        _ix.append(player.ears.Hints())
    k = (c["heard"], c["a"])
    if k not in _seen:
        _seen[k] = player.memory(c, c["heard"], _ix[0])[0]
    return _seen[k] >= SHARE


def play(plan, heard, model, bar, sure=.92, gold=None):
    """-> (time, right?, why). bar None: today's rule (Sonnet itself says it is sure). gold: the right letter, needed for the heard-choice rule"""
    k, why = N.end_time(heard)
    ok = lambda c: WORDS or letter(c["a"]) or not B.is_mc(c["heard"])
    t = min([c["t"] + c["lat"] for c in plan if (c["p"] >= (QSURE if c.get("quick") else SQSURE if c.get("sq") else sure) or c["p"] >= SECOND and second_opinion(c)) and (ok(c) or c["p"] >= ONEWORD and one_way(as_choice(c["a"], c["heard"]))) and (not ASKED or really(c["heard"]))], default=1e9)
    if t < k:
        k, why = t, "sure"
    if MATCH <= 1:
        t, x = heard_choice(plan, heard, MATCH)
        if t < k:
            k, why = t, "heard choice"
    if FITS:
        def fit(t, x):
            c = next((c for c in sorted((c for c in plan if c["t"] + c["lat"] <= t and not c.get("quick")), key=lambda c: -c["t"])), None)
            return c if c and B.is_mc(x) and fits(c, x) else None
        t, c = next(((t, c) for t, x in moments(plan, heard) if t < k and (c := fit(t, x))), (1e9, None))
        if t < k:
            k, why, fitted = t, "worded like W", c
    if bar is not None:
        ms = [(t, x) for t, x in moments(plan, heard) if t < k and really(x)]
        if ms:
            p = model([feats(plan, x, t) for t, x in ms])
            hit = np.nonzero(p >= np.array([QBAR if over(x) else bar for _, x in ms]))[0]
            if len(hit):
                k, why = ms[hit[0]][0], "early"
    if bar is not None and STEADY:
        t = next((t for t, x in moments(plan, heard) if t < k and steady(sorted((c for c in plan if c["t"] + c["lat"] <= t), key=lambda c: c["t"] + c["lat"]), x)), None)
        if t is not None:
            k, why = t, "steady"
    if k > 1e8:
        return None, False, why
    if why == "worded like W":
        return k, bool(fitted["ok"]), why
    if why == "heard choice":
        return k, x == gold, why
    if why == "sure":
        return k, bool(next(c for c in plan if c["t"] + c["lat"] == k)["ok"]), why
    return k, answer(plan, k, True), why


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
                t, ok, why = play(*M[key], models[v], bar, gold=q["gold"][0]) if key in M else (None, False, "none")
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
    print(f"{STREAM} ({FAST}), window {WIN} s, reader runs on {RUN} s, trained on {len(items())} tossups")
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
