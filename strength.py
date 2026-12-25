"""How strong is the opponent? Real students (ISOBowl, Oct 2026) sorted into levels; belief over levels = David's rating, then Bayes after every tossup; the belief picks the buzz bar.
  python3 strength.py          best bar per level, how fast it learns, preset / learning / both vs a flat 92%, all on held-out questions
1 v 1, no bonuses. Rooms hold up to 8 players and only the first buzz is seen, so each player's own timing is a competing-risks estimate."""
import collections, json, math, os, sys
import numpy as np
import iso_levels as I

BARS = (.98, .95, .92, .9, .85, .8, .7, .6, .5)
NB, WPS, N = 20, I.WPS, 23              # NB bins of the question + one for "after it ends"
TOP = tuple(float(x) for x in os.environ.get("TOP", "2,4").split(","))      # invented levels above the data: elite timing at 2x / 4x the rate
END0, END1 = (float(x) for x in os.environ.get("END", ".3,.5").split(","))      # assumed: seconds after the last word a student buzzes = END0 + random(END1)
SURE = float(os.environ.get("SURE", 0))                                        # added to the invented levels' accuracy
FASTER = float(os.environ.get("FASTER", 0))                                    # what if every check came back this many seconds sooner
NAMES = (*I.NAMES, *(f"elite x{x:g}" for x in TOP))


def fit(Q, L, lv, keep):
    """-> hazard[level, bin], right[level, early/late], ease{question}"""
    K = len(I.NAMES)
    risk, ev = np.zeros((K, NB + 1)), np.zeros((K, NB + 1))
    room, tot = np.zeros(NB + 1), np.zeros(NB + 1)
    ok = np.zeros((K, 2, 2))
    rows = collections.defaultdict(list)
    for u, i, w, e in L:
        if i in keep:
            n = len(Q[i]["words"])
            b = NB + 1 if w > n + 2 else NB if w > n - .5 else min(NB - 1, int(NB * (w - .5) / n))
            rows[i].append((lv.get(u, 1), b, e))
    for r in rows.values():
        for l, b, e in r:
            risk[l, :b + 1] += 1; room[:b + 1] += 1 / 7          # about 7 players a room
            if e is not None:
                ev[l, b] += 1; tot[b] += 1; ok[l, int(b == NB), int(e)] += 1
    T = np.clip(tot / room, 0, .97)
    h = ev / risk * np.where(T > 0, -np.log1p(-T) / np.maximum(T, 1e-9), 1)
    for l in range(K):                                             # smooth the thin early bins
        h[l, :NB] = np.convolve(np.pad(h[l, :NB], 2, mode="edge"), np.ones(5) / 5, "valid")
    ease = {}
    for i, r in rows.items():
        x = sum(h[l, :b + 1].sum() for l, b, _ in r)
        ease[i] = (sum(e is not None for *_, e in r) + 3) / (x + 3)
    right = (ok[:, :, 1] + 6) / (ok.sum(2) + 10)
    return np.vstack([h, *(x * h[-1] for x in TOP)]), np.vstack([right, *(np.minimum(.97, right[-1:] + SURE) for _ in TOP)]), ease


def bot(q, plan, bar):
    """-> (interrupt time or inf, right?, right at the end?), seconds from the first word"""
    end = len(q["words"]) / WPS
    c = [{**x, "lat": max(.2, x["lat"] - FASTER)} for x in plan if "lat" in x and "ok" in x]
    fin = [x for x in c if x["t"] + x["lat"] <= end + .4 + 2.2]
    f = bool(fin and fin[-1]["ok"])
    hit = [(x["t"] + x["lat"], x["ok"]) for x in c if x["p"] >= bar and x["t"] + x["lat"] < end + .4]
    t, o = min(hit, default=(math.inf, False))
    return t, bool(o), f


def world(Q, res, keep, h, right, ease):
    """arrays per question: bot[q, bar] = (time, ok, final), student time bins"""
    ks = [i for i in keep if str(i) in res and i in ease]
    B = np.array([[bot(Q[i], res[str(i)], b) for b in BARS] for i in ks], float)
    end = np.array([len(Q[i]["words"]) / WPS for i in ks])
    m = np.array([ease[i] for i in ks])
    return {"B": B, "end": end, "m": m, "h": h, "r": right}


def sample(W, rng, lev, q):
    """student's own buzz -> (time, right?, interrupt?, would know it at the end?)"""
    p = 1 - np.exp(-W["h"][lev] * W["m"][q])
    hit = np.nonzero(rng.random(NB + 1) < p)[0]
    know = rng.random() < (1 - np.prod(1 - p)) * W["r"][lev, 1]
    if not len(hit):
        return math.inf, False, False, know
    b, end = hit[0], W["end"][q]
    early = b < NB
    t = end * (b + rng.random()) / NB if early else end + END0 + rng.exponential(END1)
    return t, rng.random() < W["r"][lev, int(not early)], early, know


def tossup(W, rng, lev, q, bi):
    """-> (LeBot's points minus the student's, what LeBot saw: (bin, kind))   kind: 'mine' (I buzzed first), 'right', 'wrong', 'none'"""
    tb, okb, fin = W["B"][q, bi]; end = W["end"][q]
    ts, oks, early, know = sample(W, rng, lev, q)
    t = min(tb, end + .4)
    b = lambda x: NB if x >= end else int(NB * x / end)
    if t <= ts:
        if t < end:
            return (4 if okb else -4 - 4 * know), (b(t), "mine")
        return (4 if fin else -4 * know), (NB - 1, "mine")
    if oks:
        return -4, (b(ts), "right")
    return (4 if early else 0) + 4 * fin, (b(ts), "wrong")


def like(h, r, seen):
    """P(what LeBot saw | level) for every level"""
    b, kind = seen
    if kind == "mine":
        return np.exp(-h[:, :b].sum(1))
    a = r[:, int(b == NB)]
    return np.exp(-h[:, :b].sum(1)) * -np.expm1(-h[:, b]) * (a if kind == "right" else 1 - a)


def values(W, rng, n):
    """average points per tossup for LeBot, [level, bar], same random numbers for every bar"""
    V = np.zeros((len(NAMES), len(BARS)))
    for l in range(len(NAMES)):
        for _ in range(n):
            q, s = rng.integers(len(W["end"])), rng.integers(1 << 31)
            for b in range(len(BARS)):
                V[l, b] += tossup(W, np.random.default_rng(s), l, q, b)[0] / n
    return V


def prior(level, spread=1.0):
    p = np.exp(-.5 * ((np.arange(len(NAMES)) - level) / spread) ** 2)
    return p / p.sum()


def job(seed, matches=250, n=700):
    f = I.OUT / "iso.json"
    Q, L = I.load(); lv, _ = I.levels(L); res = json.loads(f.read_text())
    rng = np.random.default_rng(seed)
    ids = sorted({i for _, i, *_ in L}); half = set(rng.permutation(ids)[:len(ids) // 2].tolist())
    A = world(Q, res, sorted(half), *fit(Q, L, lv, half)); rest = set(ids) - half
    Z = world(Q, res, sorted(rest), *fit(Q, L, lv, rest))
    VA, VZ = values(A, rng, n), values(Z, rng, n)
    K, flat, f95 = len(NAMES), BARS.index(.92), BARS.index(.95)
    out, belief = {}, np.zeros((K, N + 1, K))
    for l in range(K):
        for name, p0, learn in (("flat 92%", None, 0), ("flat 95%", "95", 0), ("right preset", prior(l, .01), 0), ("preset one too low", prior(max(0, l - 1), .01), 0), ("learns, no preset", np.ones(K) / K, 1),
                                ("preset + learns", prior(l), 1), ("one too low + learns", prior(max(0, l - 1)), 1)):
            pts = []
            for g in range(matches):
                r = np.random.default_rng([seed, l, g]); p, s = p0, 0
                for k, q in enumerate(r.choice(len(Z["end"]), N, replace=len(Z["end"]) < N)):
                    if name == "learns, no preset":
                        belief[l, k] += p / matches
                    bi = flat if p is None else f95 if isinstance(p, str) else int((p @ VA).argmax())
                    d, seen = tossup(Z, np.random.default_rng([seed, l, g, k]), l, q, bi)
                    s += d
                    if learn:
                        p = p * like(A["h"], A["r"], seen); p = p / p.sum()
                if name == "learns, no preset":
                    belief[l, N] += p / matches
                pts.append(s)
            pts = np.array(pts)
            out[l, name] = (pts.mean(), ((pts > 0) + .5 * (pts == 0)).mean())
    return VA, VZ, out, belief


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(job, range(8)))
    V = np.mean([r[1] for r in R], 0) * N
    print("points per 23 tossups by bar (1 v 1)\n" + " " * 10 + "".join(f"{b:7.0%}" for b in BARS))
    for l, nm in enumerate(NAMES):
        print(f"{nm:10}" + "".join(f"{x:+7.1f}" for x in V[l]), " best", f"{BARS[int(V[l].argmax())]:.0%}")
    cols = list(dict.fromkeys(k for _, k in R[0][2]))
    print("\nheld-out questions: points a match / chance to win\n" + " " * 10 + "".join(f"{c:>22}" for c in cols))
    for l, nm in enumerate(NAMES):
        print(f"{nm:10}" + "".join(f"{np.mean([r[2][l, c][0] for r in R]):+13.1f} / {np.mean([r[2][l, c][1] for r in R]):4.0%}" + " " for c in cols))
    D = np.array([[np.mean([r[2][l, c][0] - r[2][l, 'flat 92%'][0] for l in range(len(NAMES))]) for c in cols] for r in R])
    print("gain over flat 92%, average level:", "  ".join(f"{c} {D[:, i].mean():+.1f} (se {D[:, i].std(ddof=1) / math.sqrt(len(R)):.1f})" for i, c in enumerate(cols)))
    B = np.mean([r[3] for r in R], 0)
    print("\nno preset: belief in the true level, and within one level, after 0/5/10/23 tossups")
    for l, nm in enumerate(NAMES):
        print(f"{nm:10}", "  ".join(f"{B[l, k, l]:4.0%}/{B[l, k, max(0, l - 1):l + 2].sum():4.0%}" for k in (0, 5, 10, 23)))
