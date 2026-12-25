"""Jev as the second opinion on when to buzz: Sonnet answers, Jev judges whether that answer will be ruled right. Jev credit: one call per check with odds >= 0.5.
  ask [flux|nova]    score [flux|nova]"""
import itertools, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import jev
import vod_bench as B
import vod_cuts as C
import vod_ears as E
import vod_ready as R

EARS = sys.argv[2] if len(sys.argv) > 2 else "flux"


def ask():
    jobs, out = [], {}
    for v in R.VS:
        out[v] = json.load(open(E.F(v, f"odds-{EARS}")))
        for q in C.data(v)[0]:
            traj = []
            for c in out[v][str(q["n"])]:
                if "a" not in c:
                    continue
                traj.append((len(c["heard"].split()) - 1, c["a"][:80]))
                if c["p"] >= .5 and "j" not in c:
                    jobs.append((c, q["cat"], traj[-5:]))

    def one(j):
        c, cat, traj = j
        t0 = time.perf_counter()
        p = jev.p_correct(c["heard"], cat, traj, 5)
        if p is not None:
            c["j"], c["jl"] = p, round(time.perf_counter() - t0, 3)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, jobs))
    for v in R.VS:
        E.F(v, f"odds-{EARS}").write_text(json.dumps(out[v], indent=1, ensure_ascii=False))
    L = sorted(c["jl"] for c, *_ in jobs if "jl" in c)
    print("asked", len(jobs), "failed", sum("j" not in c for c, *_ in jobs), "delay median", L[len(L) // 2] if L else None)


DATA = {}


def rows():
    for v in R.VS:
        if v not in DATA:
            DATA[v] = (json.load(open(E.F(v, f"odds-{EARS}"))), E.heard(v, EARS), json.load(open(E.F(v, "cuts"))), C.data(v)[0])
        P, H, cuts, qs = DATA[v]
        for q in qs:
            yield v, q, H[str(q["n"])], P[str(q["n"])], cuts[str(q["n"])]


def score(fire, jev_delay=.12):
    """fire(check) -> buzz? Reuses vod_ears.play by turning the rule into a 0/1 odds."""
    pts, first, bad = {v: 0 for v in R.VS}, 0, 0
    for v, q, h, plan, cuts in rows():
        pl = [{**c, "p": float(fire(c)), "lat": c["lat"] + jev_delay} for c in plan if "ok" in c]
        t, ok, _ = E.play(q, h, pl, .5)
        res = {"first": {"buzz": {"t": t}, "ok": ok}}
        if q.get("reread"):
            c = cuts[5]
            res["reread"] = {"buzz": {"t": c["t"]} if c and c["t"] else None, "ok": bool(c and c["ok"])}
        b, r, lab = B.outcome(q, res)
        pts[v] += b - r
        first += lab in ("bot first", "bot only")
        bad += lab == "bot wrong interrupt"
    return pts, first, bad


if __name__ == "__main__":
    if sys.argv[1] == "ask":
        ask()
    ck = [c for *_, plan, _ in rows() for c in plan if "j" in c and "ok" in c]
    auc = lambda k: (lambda a, b: sum((x > y) + .5 * (x == y) for x in a for y in b) / len(a) / len(b))([k(c) for c in ck if c["ok"]], [k(c) for c in ck if not c["ok"]])
    print(f"telling right from wrong (0.5 = coin flip): Sonnet {auc(lambda c: c['p']):.3f}, Jev {auc(lambda c: c['j']):.3f}, average {auc(lambda c: c['p'] + c['j']):.3f}")
    j = lambda c: c.get("j", 0)
    fam = {"Sonnet alone": ([(T,) for T in (.97, .95, .92, .9, .88, .85, .8)], lambda T: lambda c: c["p"] >= T, 0),
           "Jev alone": ([(T,) for T in (.98, .95, .92, .9, .85, .8, .7, .6)], lambda T: lambda c: j(c) >= T, .12),
           "both must agree": (list(itertools.product((.92, .9, .85, .8, .7, .6), (.95, .9, .8, .7, .6, .5, .3))), lambda a, b: lambda c: c["p"] >= a and j(c) >= b, .12),
           "average": ([(T,) for T in (.95, .92, .9, .88, .85, .82, .8, .75, .7)], lambda T: lambda c: "j" in c and (c["p"] + c["j"]) / 2 >= T, .12)}
    for name, (grid, mk, d) in fam.items():
        tab = {g: score(mk(*g), d) for g in grid}
        lo = []
        for v in R.VS:
            g = max(grid, key=lambda g: sum(tab[g][0][u] for u in R.VS if u != v))
            lo.append((g, tab[g][0][v]))
        print(f"{name:16} left-out avg {sum(z[1] for z in lo) / 4:+.1f} {lo}")
        for g in sorted(grid, key=lambda g: -sum(tab[g][0].values()))[:3]:
            p, f, b = tab[g]
            print(f"      {g}: {list(p.values())} avg {sum(p.values()) / 4:+.1f}  beat humans {f}  wrong interrupts {b}")
