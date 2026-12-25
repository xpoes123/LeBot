"""LeBot vs whole fields of top students on the same questions. Settings and early-buzz model frozen from vod_early.py (trained without any NSBA question).
  map     join the same tossup across the 10 NSBA season 1 rooms, one answer key (majority of the rooms' rulings) -> vods/nsba1_map.json
  one     NSBA season 1: LeBot in every room (real audio), then against all ~40 students at once
  four    NSBA 4: LeBot reading the text vs every room's exact buzz words, then against the whole field at once
  python3 nsba_field.py one|four [window] [seconds the reader runs on]"""
import collections, difflib, json, os, re, sys
import numpy as np

CMD, ARGS = sys.argv[1], sys.argv[2:]
sys.argv = [sys.argv[0], *(ARGS or ["1.5"])]
sys.argv += [".5"] if len(sys.argv) == 2 else []
import vod_early as E
B, N, C, O = E.B, E.N, E.C, E.O

PACKETS = {"packet 1": ("7V2sxvkgr4Y", "Dr0TMJThSLE", "Llv9yADVLGU", "Hj7e3SmjrBU", "ne22Z4u0z8U"), "packet 2": ("L54LJ48LI54", "PG1B47M-ZJ0", "KsFIvkc0UKE", "zQ1NCAQNXsA", "xZ3f6cYMoYw")}
ROOMS = [v for vs in PACKETS.values() for v in vs]
MAP = C.HERE / "vods/nsba1_map.json"
STOP = set("the of a in what is and to which following three by that one two w x y z short answer multiple choice are".split())
KEY = {"red": "Z) red", "mudflow": "Y) mudflow", "fluorine": "W) fluorine", "phenolphthalein": "W) phenolphthalein", "september": "Y) September", "carbon monoxide": "Y) carbon monoxide",
       "diagonal": "Y) diagonal straight line followed by a horizontal line", "vapor": "Z) it has a higher vapor pressure than predicted by Raoult's law", "choice not read": "Z) it has a higher vapor pressure than predicted by Raoult's law",
       "isopentane": "1, 3, 2", "1, 3, 2": "1, 3, 2", "one, three, two": "1, 3, 2"}
nw = lambda s: re.sub(r"\W", "", s.lower())
words = lambda v: json.load(open(B.AUDIO / f"{v}.dg.json"))["results"]["channels"][0]["alternatives"][0]["words"]
stop_at = lambda q: q["end"] or q["buzzes"][0][0]


def make_map():
    out = {}
    for pk, vs in PACKETS.items():
        G = []
        for v in vs:
            w, d = words(v), json.load(open(C.HERE / f"vods/{v}.json"))
            for q in d["tossups"]:
                g = q["gold"].lower()
                q["gold"] = next((k for a, k in KEY.items() if a in g and not (a == "red" and "red" not in re.findall(r"[a-z]+", g))), q["gold"])
                q["mc"] = q["mc"] or bool(re.match(r"[WXYZ]\) ", q["gold"]))
                t = {nw(x["word"]) for x in w if q["start"] <= x["start"] <= stop_at(q)} - STOP
                fit = lambda x: len(x[0] & t) / max(1, min(len(x[0]), len(t)))
                best = max((x for x in G if v not in x[1]), key=fit, default=None)
                if best and fit(best) >= .5:
                    best[1][v] = q["n"]; best[0].update(t)
                else:
                    G.append((set(t), {v: q["n"]}))
            (C.HERE / f"vods/{v}.json").write_text(json.dumps(d, indent=1, ensure_ascii=False))
        out[pk] = [r for _, r in G if len(r) >= 3]
        print(pk, [len(r) for r in out[pk]])
    MAP.write_text(json.dumps(out))


def lebot(plan, heard, model, gold=None):
    E.QSURE = .92 if "o" in E.FAST else .95
    return E.play(plan, heard, model, float(os.environ.get("EARLY", .88)), gold=gold and gold[0])


def tally(name, rows):
    a, b = sum(x for x, *_ in rows), sum(y for _, y, *_ in rows)
    print(f"{name:34} LeBot {a:4} - {b:<4} both teams | won {sum(x > y for x, y, *_ in rows):3} of {len(rows)}, {'WIN' if a > b else 'LOSS' if a < b else 'tie'}")
    return a > b, a == b


def field(name, rows):
    """rows: (LeBot's place in the question, right?, [(place, right?) first buzz of every room], label)"""
    won = [(ok and all(p < h for h, k in hs if k)) for p, ok, hs, _ in rows]
    rooms = [(ok and p < h) if k else ok for p, ok, hs, _ in rows for h, k in hs]
    lost = [(lab, p, min(h for h, k in hs if k)) for (p, ok, hs, lab), w in zip(rows, won) if not w and ok and any(k for _, k in hs)]
    first = sum(p < min([h for h, _ in hs]) for p, _, hs, _ in rows)
    print(f"{name}: right before EVERY room's right buzz on {sum(won)} of {len(rows)} tossups ({sum(won) / len(rows):.0%}); against a single room's first buzz {np.mean(rooms):.0%}; "
          f"buzzed before everybody on {first}, wrong answers {sum(not ok for _, ok, *_ in rows)}")
    return won, lost


def season_one(model):
    M = json.load(open(MAP))
    res = {}
    for v in ROOMS:
        D, rows = E.match(v), []
        for q in N.QS(v):
            r = {}
            for name, *_ in B.passes(q):
                k = f"{q['n']}|{name}"
                t, ok, why = lebot(*D[k], model, q["gold"]) if k in D else (None, False, "none")
                r[name] = {"buzz": {"t": t} if t is not None else None, "ok": ok}
            res[v, q["n"]] = (q, r["first"]); rows.append(B.outcome(q, r))
        yield tally(v, rows)
    allrows = []
    for pk, qs in M.items():
        W = {v: words(v) for v in PACKETS[pk]}
        rows = []
        for r in qs:
            ref = max(r, key=lambda v: (res[v, r[v]][0]["end"] is not None, stop_at(res[v, r[v]][0]) - res[v, r[v]][0]["start"]))      # the room that read furthest
            seg = lambda v: [x for x in W[v] if res[v, r[v]][0]["start"] <= x["start"] and x["end"] <= stop_at(res[v, r[v]][0]) + .05]
            A = seg(ref); a = [nw(x["word"]) for x in A]; q0 = res[ref, r[ref]][0]

            def place(v, t):           # seconds into the reading of the reference room at which the same words had been said
                q, s = res[v, r[v]][0], seg(v)
                said = [x for x in s if x["end"] - q["start"] <= t]
                past = t - (said[-1]["end"] - q["start"]) if said else t
                bl = difflib.SequenceMatcher(None, a, [nw(x["word"]) for x in said], autojunk=False).get_matching_blocks()
                i = max((m.a + m.size for m in bl if m.size), default=0)
                return (A[i - 1]["end"] - A[0]["start"] if i else 0) + min(past, 5)
            hs = [(place(v, res[v, n][0]["buzzes"][0][0] - res[v, n][0]["start"]), res[v, n][0]["buzzes"][0][2]) for v, n in r.items() if res[v, n][0]["buzzes"]]
            b = res[ref, r[ref]][1]
            rows.append((place(ref, b["buzz"]["t"]) if b["buzz"] else 1e9, b["ok"], hs, q0["gold"][:30]))
        won, lost = field(f"\n{pk}, all {len(PACKETS[pk])} rooms at once", rows); allrows += rows
        print("   right but beaten (by seconds):", [(l, round(p - h, 1)) for l, p, h in lost])
    field("\nboth packets", allrows)


def four(model, react=.5):
    import nsba4
    Q, BZ = nsba4.questions(), nsba4.buzzes()
    P, T = json.loads(nsba4.OUT.read_text()), json.loads((E.LV / "nsba4-terse.json").read_text())
    WPS, rooms, rows, kinds = nsba4.I.WPS, collections.defaultdict(list), [], collections.defaultdict(list)
    for i, q in Q.items():
        n, head = len(q["words"]), P[i][0]["heard"].split(". ", 1)[0] + ". "
        heard = [[k / WPS + .06, head + nsba4.I.clean(" ".join(q["words"][:k]))] for k in range(1, n + 1)]
        t, ok, why = lebot(E.merge(P[i], T[i]), heard, model, q["gold"])
        t = 1e9 if t is None else t
        place, hs = lambda k: k / WPS if k < n else n / WPS + react, []
        for m, bz in BZ[i].items():
            bz = sorted((place(k), r, team) for k, r, _, team in bz)
            h, first = bz[0], bz[0]
            hs.append((h[0], h[1]))
            right = any(r for _, r, _ in bz)
            if t < h[0]:
                a = (4, 0) if ok else (0, 4 * (t < n / WPS) + 4 * right)
            elif h[1]:
                a = (0, 4)
            else:
                pen, rest = 4 * (h[0] < n / WPS), [x for x in bz[1:] if x[1] and x[2] != h[2]]
                a = (pen, 4) if rest and rest[0][0] <= t else (pen + 4, 0) if ok else (pen, 4 * bool(rest))
            rooms[m].append((*a, i))
        rows.append((t, ok, hs, q["gold"][:25])); kinds[q["type"]].append(rows[-1])
    w = [tally(f"game {k + 1}", r) for k, r in enumerate(rooms.values())] if "-v" in ARGS else [(sum(a for a, *_ in r) > sum(b for _, b, _ in r), 0) for r in rooms.values()]
    al = [x for r in rooms.values() for x in r]
    print(f"\nstudents' end buzz {react} s after the last word: LeBot wins {sum(x for x, _ in w)} of {len(w)} games; points {sum(a for a, *_ in al)}-{sum(b for _, b, _ in al)} vs both teams")
    field("   the whole field at once", rows)
    got, heard_n = collections.Counter(), collections.Counter()       # one giant room: who has the earliest right buzz?
    for (i, q), (t, ok, *_) in zip(Q.items(), rows):
        end = len(q["words"]) / WPS
        c = [(k / WPS if k < len(q["words"]) else end + react, u, team) for bz in BZ[i].values() for k, r, u, team in bz if r]
        c += [(t, "LeBot", "LeBot")] if ok else []
        for team in {x[3] for bz in BZ[i].values() for x in bz}:
            heard_n[team] += 1
        if c:
            top = [x for x in c if x[0] == min(c)[0]]
            for x in top:                                              # ties split
                got["team", x[2]] += 1 / len(top); got["player", x[1]] += 1 / len(top)
    print("   giant room, tossups won: LeBot", round(got["team", "LeBot"], 1), "| teams", [(a[1], round(b, 1)) for a, b in got.most_common() if a[0] == "team" and a[1] != "LeBot"][:5],
          "| best players", [round(b, 1) for a, b in got.most_common() if a[0] == "player" and a[1] != "LeBot"][:3])
    if react == .5:
        for k, r in kinds.items():
            field(f"      {k}", r)


if __name__ == "__main__":
    if CMD == "map":
        make_map(); sys.exit()
    model = E.Model(E.text_sets() + [x for v in E.FOUR for x in E.match(v).values()])
    print(f"answer window {E.WIN} s, reader runs on {E.RUN} s")
    if CMD == "one":
        w = list(season_one(model)); print(f"games won {sum(a for a, _ in w)}, tied {sum(b for _, b in w)}, of {len(w)}")
    else:
        for r in (.5, .2, 0.0):
            four(model, r)
