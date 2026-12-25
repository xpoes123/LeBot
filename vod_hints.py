"""Do hint words make Flux hear better? Same clips, four ways, played in real time (Deepgram credit only).
  ./botvenv/bin/python vod_hints.py listen none format fixed smart [--few]     python3 vod_hints.py score"""
import asyncio, collections, json, os, re, sys
import ears
import vod_bench as B
import vod_cuts as C
import vod_ref as F

OUT = os.path.expanduser("~/data/lebot/hints.{}.json")
VS = [*F.NSBA, "6PeJtR8a22I", "8tAr9lY8zuk", "pzFvU09-qNQ", "xBDoz923OHg"]
QS = lambda v: json.load(open(C.HERE / f"vods/{v}.json"))["tossups"]


async def listen(ways, few):
    import answerer  # noqa: F401  (.env)
    from vod_flux import flux
    H, gate = ears.Hints(), asyncio.Semaphore(48)

    def hint(way):
        def f(text):
            cat = next((c for p, c in B.CATS if re.search(p, " ".join(text.split()[:6]), re.I)), None)
            w = H.words(text, cat, way == "smart")
            return w + ears.FORMAT[-4:] if w else None        # keep W X Y Z
        return f if way in ("fixed", "smart") else None

    async def one(way, out, v, q, name, s, cut):
        async with gate:
            out[f"{v}|{q['n']}|{name}"] = await flux(B.clip(v, s, cut), hint(way), () if way == "none" else ears.FORMAT)
    for way in ways:
        out = {}
        r = await asyncio.gather(*(one(way, out, v, q, *p) for v in (VS[::5] if few else VS) for q in QS(v)[:6 if few else None] for p in B.passes(q)), return_exceptions=True)
        json.dump(out, open(OUT.format(way), "w"))
        print(way, len(out), "clips, failed", [repr(x)[:150] for x in r if x][:3], flush=True)


def score():
    from vod_flux import arrivals, norm
    refs, H = json.load(open(F.OUT)), ears.Hints()
    known, ways = {w for w, r in zip(H.vocab, H.rare) if r > .4}, [w for w in ("none", "format", "fixed", "smart") if os.path.exists(OUT.format(w))]
    D = {w: json.load(open(OUT.format(w))) for w in ways}
    keys = set.intersection(*(set(d) for d in D.values()))
    for part, vs in (("NSBA packet 1", F.NSBA[:5]), ("NSBA packet 2 (not in the bank)", F.NSBA[5:]), ("Nevada/LADWP", VS[10:])):
        W = {v: json.load(open(B.AUDIO / f"{v}.dg.json"))["results"]["channels"][0]["alternatives"][0]["words"] for v in vs}
        print("\n" + part)
        for way in ways:
            hit = tot = head = mc = false = words = 0; lag = []; miss = collections.Counter()
            for v in vs:
                for q in QS(v):
                    for name, s, cut in B.passes(q):
                        k = f"{v}|{q['n']}|{name}"
                        if k not in keys or not D[way][k]: continue
                        got = D[way][k][-1][1]; g = {w.rstrip("s") for w in ears.word(got)}
                        z = refs[v][str(q["n"])]
                        w = [(norm(x["word"]), x["end"] - s) for x in W[v] if s - .05 <= x["start"] and x["end"] <= cut]
                        offline = {x.rstrip("s") for a, _ in w for x in [a]}
                        truth = {x for x in ears.word(z["text"])} if z["text"] else set()
                        # science words printed in the question AND spoken before the clip ends (some way or the offline transcript heard it)
                        said = {x for x in truth if x in known and (x.rstrip("s") in offline or any(x.rstrip("s") in {y.rstrip("s") for y in ears.word(D[u][k][-1][1])} for u in ways if D[u][k]))}
                        if not z["text"]:
                            said = {a for a, _ in w if a in known}
                        tot += len(said); ok = {x for x in said if x.rstrip("s") in g}; hit += len(ok); miss.update(said - ok)
                        ref = truth | {a for a, _ in w}; ref = {x.rstrip("s") for x in ref}
                        false += len({x for x in g if x in known and x not in ref and not any(x[:5] == y[:5] for y in ref)}); words += len(g)
                        lag += arrivals(D[way][k], w)
                        if q["mc"] and name == "first": mc += 1; head += bool(re.search(r"multiple.{0,3}choice", got, re.I))
            lag.sort(); print(f"  {way:7} science words heard {hit}/{tot} ({100 * hit / max(1, tot):.1f}%) | invented {false} | 'multiple choice' {head}/{mc} | word delay {lag[len(lag) // 2]:.2f} s, 90th {lag[int(.9 * len(lag))]:.2f} | missed {[a for a, _ in miss.most_common(9)]}")


if __name__ == "__main__":
    a = sys.argv[2:]
    asyncio.run(listen([x for x in a if x[0] != "-"], "--few" in a)) if sys.argv[1] == "listen" else score()
