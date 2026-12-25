"""Same matches, same prompt, same rule; only the transcriber changes (nova-3 vs Flux). Deepgram + claude -p, no API credit.
  ./botvenv/bin/python vod_ears.py listen     python3 vod_ears.py ask     python3 vod_ears.py score"""
import asyncio, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import vod_bench as B
import vod_cuts as C
import vod_ready as R
import vod_sim as S
from vod_dense import grid

F = lambda v, k: C.HERE / f"vods/{v}.{k}.json"
WIN = 2.2      # 75th percentile of human buzz-to-answer times (vod_anstime.py)


async def listen():
    import answerer  # noqa: F401  (.env)
    from vod_flux import flux
    gate = asyncio.Semaphore(14)
    for v in R.VS:
        res = {}

        async def one(q):
            async with gate:
                cut = q["buzzes"][0][0] if q["buzzes"] else q["end"]
                res[str(q["n"])] = await flux(B.clip(v, q["start"], cut))
        await asyncio.gather(*(one(q) for q in C.data(v)[0]))
        F(v, "flux").write_text(json.dumps(res))
        print(v, len(res), flush=True)


def heard(v, ears):
    if ears == "nova":
        return {n: x["first"]["heard"] for n, x in json.load(open(F(v, "ears.results"))).items()}
    return json.load(open(F(v, "flux")))


def ask():
    todo, out = [], {}
    for v in R.VS:
        for e in ("nova", "flux"):
            f, H = F(v, f"odds-{e}"), heard(v, e)
            out[v, e] = json.load(open(f)) if f.exists() else {n: [{"t": t, "heard": w} for t, w in grid({"heard": h})] for n, h in H.items()}
            todo += [(q["cat"], c, q) for q in C.data(v)[0] for c in out[v, e][str(q["n"])]]
    from vod_rough import one
    with ThreadPoolExecutor(22) as ex:
        list(ex.map(lambda a: one(a[0], a[1]), todo))
    R.grade([(q, c) for _, c, q in todo])
    for k, d in out.items():
        F(k[0], f"odds-{k[1]}").write_text(json.dumps(d, indent=1, ensure_ascii=False))
    print("checks", len(todo), "failed", sum("lat" not in c for _, c, _ in todo))


def play(q, h, plan, T, fast=0.0):
    good = [c for c in plan if "ok" in c]
    back = lambda c: c["t"] + c["lat"] - fast
    k = C.known_end(q, {"heard": h, "buzz": None})
    if not (k and (q["end"] is None or k >= q["end"] - q["start"] - .3)):
        moved = [m[0] for a, m in zip([[0, ""]] + h, h) if m[1] != a[1]]
        k = (moved[-1] if moved else 0) + 1.5
    t = min([back(c) for c in good if c["p"] >= T], default=1e9)
    how, t = ("early", t) if t < k else ("end", k)
    have = [c for c in good if back(c) <= t + WIN and c["t"] <= t + .5]
    return t, bool(have and max(have, key=lambda c: c["t"])["ok"]), how


def score(e, T, fast=0.0):
    pts, first, bad, log = {}, 0, 0, []
    for v in R.VS:
        P, H, cuts = json.load(open(F(v, f"odds-{e}"))), heard(v, e), json.load(open(F(v, "cuts")))
        for q in C.data(v)[0]:
            n = str(q["n"])
            t, ok, how = play(q, H[n], P[n], T, fast)
            res = {"first": {"buzz": {"t": t}, "ok": ok}}
            if q.get("reread"):
                c = cuts[n][5]
                res["reread"] = {"buzz": {"t": c["t"]} if c and c["t"] else None, "ok": bool(c and c["ok"])}
            b, h, lab = B.outcome(q, res)
            pts[v] = pts.get(v, 0) + b - h
            first += lab in ("bot first", "bot only")
            bad += lab == "bot wrong interrupt"
            log.append((v, q["n"], round(t, 2), how, ok, lab))
    return pts, first, bad, log


if __name__ == "__main__":
    if sys.argv[1] == "listen":
        asyncio.run(listen())
    elif sys.argv[1] == "ask":
        ask()
    else:
        Ts, tab = (.97, .95, .92, .9, .88, .85, .8), {}
        for e in ("nova", "flux"):
            for T in Ts:
                tab[e, T] = p, f, bad, _ = score(e, T)
                print(f"{e} bar {T:.2f}: {list(p.values())} avg {sum(p.values()) / 4:+.1f}  beat humans {f} of 132  wrong interrupts {bad}")
            lo = [(max(Ts, key=lambda T: sum(tab[e, T][0][u] for u in R.VS if u != v)), v) for v in R.VS]
            print("   bar picked on the other three:", [(T, tab[e, T][0][v]) for T, v in lo], f"avg {sum(tab[e, T][0][v] for T, v in lo) / 4:+.1f}")
        for e in ("nova", "flux"):
            print(e, "the lost ones in 2016:", [(n, t, how, ok, lab) for v, n, t, how, ok, lab in tab[e, .9][3] if v == "6PeJtR8a22I" and n in (2, 4, 5, 7, 11, 17, 20, 22, 23, 32, 35)])
