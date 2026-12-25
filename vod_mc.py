"""Multiple choice before the choice is read: which answers in words may buzz, and buzzing locally when a choice matches what is already known.
Tuned on the four matches (each left out of training) and the October ISOBowl rooms (3 folds).   python3 vod_mc.py [window]"""
import collections, json, os, random, sys
import numpy as np
import vod_early as E
import vod_terse as T
import iso_levels as I

LV, WPS = E.LV, I.WPS
BAR = .9 if E.WIN < 1.9 else .86


def versus(t, ok, end, bz):
    if not bz:
        return (4, 0) if ok else (0, 0)
    h, right = bz[0], any(r for _, r, _ in bz)
    if t < h[0]:
        return (4, 0) if ok else (0, 4 * (t < end) + 4 * right)
    if h[1]:
        return 0, 4
    pen, rest = 4 * (h[0] < end), [x for x in bz[1:] if x[1] and x[2] != h[2]]
    return (pen, 4) if rest and rest[0][0] <= t else (pen + 4, 0) if ok else (pen, 4 * bool(rest))


def rooms(Q):
    out = collections.defaultdict(list)
    for s in I.EVENTS:
        for g in json.loads((I.D / f"{s}.json").read_text())["tournament"]["games"]:
            f = I.D / f"games/{g['id']}.json"
            for x in (json.loads(f.read_text()).get("scorelog") or []) if f.exists() else ():
                i = str(x["slots"][0]["questionId"])
                if i in Q:
                    n = len(Q[i]["words"])
                    out[i].append(sorted(((min(a["buzzPosition"] + 1, n) / WPS if isinstance(a.get("buzzPosition"), int) and a["buzzPosition"] + 1 < n else n / WPS + .5),
                                          "orrect" in a["outcome"] and "ncorrect" not in a["outcome"], a["teamId"]) for r in x["results"] if r["playedAs"] == "tossup" for a in r["attempts"]))
    return out


if __name__ == "__main__":
    raw = {f: json.loads((LV / f"{f}.json").read_text()) for f in ("iso", "iso-terse", "ssb", "ssb-terse")}
    Q = {k: T.questions("iso")[k] for k in raw["iso"]}; BZ = rooms(Q)
    print("window", E.WIN, "| ISOBowl tossups", len(Q), "multiple choice", sum(q["mc"] for q in Q.values()), "rooms", sum(map(len, BZ.values())))
    print("quick stream:", E.FAST)
    ENDS = len(sys.argv) > 4 and sys.argv[4] == "ends"
    if True:
        sets = {f: {k: E.merge(p, raw[f + "-terse"][k]) for k, p in raw[f].items()} for f in ("iso", "ssb")}
        heard = {k: [[c["t"], c["heard"]] for c in raw["iso"][k]] for k in sets["iso"]}
        for k, q in Q.items():
            head = I.prompts(q, [1])[0]["heard"].rsplit(" ", 1)[0] + " "
            heard[k] = [[j / WPS + .06, head + " ".join(q["words"][:j])] for j in range(1, len(q["words"]) + 1)]
        item = lambda p: (p, [[c["t"], c["heard"]] for c in p])
        four = {v: E.match(v) for v in E.FOUR}
        ks = sorted(Q); random.Random(1).shuffle(ks); fold = {k: i % 3 for i, k in enumerate(ks)}
        ssb, fours = [item(p) for p in sets["ssb"].values() if p], [x for v in E.FOUR for x in four[v].values()]
        iso = lambda skip=None: [item(sets["iso"][k]) for k in ks if fold[k] != skip and sets["iso"][k]]
        MF = [E.Model(ssb + fours + iso(i)) for i in range(3)]
        MV = {v: E.Model(ssb + iso() + [x for u in E.FOUR if u != v for x in four[u].values()]) for v in E.FOUR}
        rows = []
        grid = [(q, b, False, .6) for q in ((.9, .92, .95) if "o" in E.FAST else (.95,)) for b in (.92, .9, .88, .86, .84)]
        grid = [g + (.4, 1.5) for g in grid] if not ENDS else [(.92 if "o" in E.FAST else .95, .88, False, .6, a, b) for a in (0, .1, .2, .4) for b in (.4, .6, .8, 1.0, 1.5)]
        if len(sys.argv) > 4 and sys.argv[4] == "one":
            grid = [(.92, .88, False, .6, .4, 1.5, .6)]
        elif len(sys.argv) > 4 and sys.argv[4] == "qbar":
            grid = [(.92, .88, False, .6, .4, 1.5, x) for x in (.88, .8, .7, .6, .5, .4, .3, .2, 0)]
        else:
            grid = [g + (E.QBAR,) for g in grid]
        for E.QSURE, bar, E.WORDS, E.MATCH, E.O.QUIET_S, E.N.PAUSE_S, E.QBAR in grid:
            why_n = collections.Counter()
            s, sm, each = [0, 0], [0, 0], collections.Counter()
            for k in ks:
                t, ok, why = E.play(sets["iso"][k], heard[k], MF[fold[k]], bar, gold=Q[k]["gold"][0])
                t = 1e9 if t is None else t; why_n[why, ok] += 1
                for bz in BZ[k]:
                    a = versus(t, ok, len(Q[k]["words"]) / WPS, bz); s[0] += a[0]; s[1] += a[1]; each[k] += a[0] - a[1]
                    if Q[k]["mc"]:
                        sm[0] += a[0]; sm[1] += a[1]
            p, l, _ = E.score(E.FOUR, MV, bar)
            if os.environ.get("DUMP"):
                json.dump([each, [[z[0], z[1], z[6]] for z in _]], open(os.environ["DUMP"], "w"))
            rows.append((sum(a - b for a, b in p), s[0] - s[1], sm[0] - sm[1], E.QSURE, bar, E.WORDS, E.MATCH, sum(a for a, _ in p), sum(b for _, b in p)))
            print(f"  quick alone {E.QSURE:4} early {bar} at ? {E.QBAR} words {E.WORDS!s:5} match {E.MATCH:3} | matches {rows[-1][7]}-{rows[-1][8]} net {rows[-1][0]:+4} | ISOBowl net {rows[-1][1]:+5}, mc {rows[-1][2]:+5}" + (f" | ? {E.O.QUIET_S} pause {E.N.PAUSE_S} wrong int. {l.count('bot wrong interrupt')} {dict(why_n)}" if ENDS else ""), flush=True)
