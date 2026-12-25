"""Preemptive buzz: Jev (0.1 s) reads only the words and says "the question is settled"; buzz at once, Sonnet answers inside the 2.2 s window.
Flux ears. ask = one Jev call per recorded check.   python3 vod_preempt.py ask|score"""
import itertools, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import requests
import jev
import vod_bench as B
import vod_cuts as C
import vod_ears as E
import vod_ready as R

Q = {"settled": {"type": "choice", "question": "Is what this question asks for already settled, so a top player should buzz now and work out the answer in 2 seconds?",
     "criteria": {"yes": "it is clear exactly what is being asked and the facts, numbers or list items needed to answer have been read, or only an obvious last word is missing",
                  "no": "the actual ask hasn't come yet, or a number, list item, condition or answer choice that decides the answer is still to be read"}},
     "easy": {"type": "choice", "question": "Would an expert who heard only these words know the one correct answer?",
     "criteria": {"yes": "the words heard point to one specific answer", "no": "several different answers are still possible"}}}


def one(j):
    c, cat = j
    try:
        r = requests.post(jev.URL, timeout=8, headers={"Authorization": f"Bearer {os.environ['JEV_API_KEY']}"}, json={"model": "jev-latest", "questions": Q,
            "state": f"National Science Bowl tossup, category {cat}, being read aloud (live speech transcript: words may be mis-heard). It may be cut off mid-sentence. Heard so far:\n\"{c['heard']}\""})
        r.raise_for_status()
        for k, a in r.json()["answers"].items():
            c[k] = float(a["probabilities"]["yes"]) if "probabilities" in a else a["confidence"] if a["choice"] == "yes" else 1 - a["confidence"]
    except Exception as e:
        c["jerr"] = repr(e)[:100]


def ask():
    out = {v: json.load(open(E.F(v, "odds-flux"))) for v in R.VS}
    jobs = [(c, q["cat"]) for v in R.VS for q in C.data(v)[0] for c in out[v][str(q["n"])] if "settled" not in c]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, jobs))
    for v in R.VS:
        E.F(v, "odds-flux").write_text(json.dumps(out[v], indent=1, ensure_ascii=False))
    print("asked", len(jobs), "failed", sum("settled" not in c for c, _ in jobs))


D = {v: (json.load(open(E.F(v, "odds-flux"))), E.heard(v, "flux"), json.load(open(E.F(v, "cuts"))), C.data(v)[0]) for v in R.VS} if sys.argv[1] != "ask" else {}


def score(pre, bar=.95):
    """pre(check, newest finished check before it) -> buzz the moment these words arrive, before Sonnet has read them"""
    pts, first, bad, used, log = {v: 0 for v in R.VS}, 0, 0, [0, 0], []
    for v, (P, H, cuts, qs) in D.items():
        for q in qs:
            n, plan = str(q["n"]), [c for c in P[str(q["n"])] if "ok" in c]
            t, ok, how = E.play(q, H[n], plan, bar)
            for c in plan:
                tb = c["t"] + .12
                if tb >= t:
                    break
                done = [d for d in plan if d["t"] + d["lat"] <= tb]
                if pre(c, done[-1] if done else None):
                    have = [d for d in plan if d["t"] <= tb + .5 and d["t"] + d["lat"] <= tb + E.WIN]
                    t, ok, how = tb, bool(have and max(have, key=lambda d: d["t"])["ok"]), "pre"
                    used[ok] += 1
                    break
            res = {"first": {"buzz": {"t": t}, "ok": ok}}
            if q.get("reread"):
                c = cuts[n][5]
                res["reread"] = {"buzz": {"t": c["t"]} if c and c["t"] else None, "ok": bool(c and c["ok"])}
            b, r, lab = B.outcome(q, res)
            pts[v] += b - r
            first += lab in ("bot first", "bot only")
            bad += lab == "bot wrong interrupt"
            log.append((v, q["n"], how, ok, lab))
    return pts, first, bad, used, log


if __name__ == "__main__":
    if sys.argv[1] == "ask":
        ask(); sys.exit()
    show = lambda r: f"{list(r[0].values())} avg {sum(r[0].values()) / 4:+.1f}  beat humans {r[1]}  wrong interrupts {r[2]}  preemptive buzzes right/wrong {r[3][1]}/{r[3][0]}"
    print("no preemptive buzz (now):", show(score(lambda c, d: False)))
    g = lambda c, k: c.get(k, 0)
    Ts = (.98, .95, .9, .85, .8, .7, .6, .5)
    fam = {"settled": ([(a,) for a in Ts], lambda a: lambda c, d: g(c, "settled") >= a),
           "settled + one clear answer": (list(itertools.product(Ts, (.9, .7, .5))), lambda a, b: lambda c, d: g(c, "settled") >= a and g(c, "easy") >= b),
           "settled + Sonnet's last guess": (list(itertools.product(Ts, (.9, .8, .7, .6, .5, .4, .3))), lambda a, b: lambda c, d: g(c, "settled") >= a and d is not None and d["p"] >= b)}
    for name, (grid, mk) in fam.items():
        tab = {x: score(mk(*x)) for x in grid}
        lo = [max(grid, key=lambda x: sum(tab[x][0][u] for u in R.VS if u != v)) for v in R.VS]
        print(f"\n{name}: left-out avg {sum(tab[x][0][v] for x, v in zip(lo, R.VS)) / 4:+.1f}", [(x, tab[x][0][v]) for x, v in zip(lo, R.VS)])
        for x in sorted(grid, key=lambda x: -sum(tab[x][0].values()))[:3]:
            print("   ", x, show(tab[x]))
        x = max(grid, key=lambda x: sum(tab[x][0].values()))
        base = {(a, b): e for a, b, *_, e in score(lambda c, d: False)[4]}
        print("    changes:", [(a[:4], b, base[a, b], "->", e) for a, b, h, ok, e in tab[x][4] if e != base[a, b]][:24])
