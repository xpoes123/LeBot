"""Individual students from ISOBowl's October 2026 events: how early and how accurately each level of player buzzes.
  levels | ask (Sonnet on 150 of the same tossups) | fresh (questions written after the training cutoff vs old public ones, same level). Data stays in ~/data (names)."""
import collections, json, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

D, OUT = Path.home() / "data/lebot/isobowl", Path.home() / "data/lebot/levels"
EVENTS = ("lexington-online-science-tournament-3", "icsbt-3", "smh-2026")
WPS = 2.7
NAMES, CUTS = ("beginner", "average", "good", "strong", "elite"), (.4, .7, .87, .96)
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"\\[a-zA-Z]+\{[^}]*\}|\[[^\]]*\]|[\\${}*_]", " ", s or "")).strip()


def question(q):
    """-> dict or None (only plain short answer and multiple choice)"""
    if not q or q.get("imageUrl") or q["answerType"] not in ("phrase", "multiple_choice", "number", "numeric"):
        return None
    mc, opt = q["answerType"] == "multiple_choice", [clean(q.get("choice" + k)) for k in "WXYZ"]
    if mc and (not all(opt) or str(q.get("correctChoice"))[:1].upper() not in list("WXYZ")):
        return None
    stem = clean(q["questionText"]).split()
    k = str(q.get("correctChoice"))[:1].upper()
    acc = f" (accept: {clean(q['accept']) if isinstance(q['accept'], str) else q['accept']})" if q.get("accept") else ""
    return {"cat": q["subject"].upper(), "mc": mc, "stem": len(stem), "words": stem + [x for a, o in zip("WXYZ", opt) for x in [a + ","] + (o + ".").split()] if mc else stem,
            "gold": f"{k}) {opt['WXYZ'.index(k)]}" if mc else clean(q["answerText"]) + acc, "made": q["createdAt"][:10]}


def load():
    """-> Q {id: question}, looks [(player, id, words heard at first buzz in the room, None or right?)]"""
    Q, L = {}, []
    for f in (D / "questions").glob("*.json"):
        q = question(json.loads(f.read_text()).get("question"))
        if q and 6 <= q["stem"] <= 80:
            Q[int(f.stem)] = q
    for s in EVENTS:
        for g in json.loads((D / f"{s}.json").read_text())["tournament"]["games"]:
            f = D / f"games/{g['id']}.json"
            for x in (json.loads(f.read_text()).get("scorelog") or []) if f.exists() else ():
                i = x["slots"][0]["questionId"]
                if i not in Q:
                    continue
                n = len(Q[i]["words"])
                at = [a for r in x["results"] if r["playedAs"] == "tossup" for a in r["attempts"]]
                b = at[0] if at else None
                pos = b and b.get("buzzPosition")
                w = n + 4 * WPS if not b else min(pos + 1, n) if isinstance(pos, int) else n + 1.0
                for u in x["activePlayers"]["a"] + x["activePlayers"]["b"]:
                    L.append((u, i, w, "orrect" in b["outcome"] and "ncorrect" not in b["outcome"] if b and b["userId"] == u else None))
    return Q, L


def levels(L):
    """player -> level, from (right - wrong) first buzzes per tossup, shrunk; players with 40+ tossups"""
    n, s = collections.Counter(), collections.Counter()
    for u, _, _, ev in L:
        n[u] += 1
        s[u] += 0 if ev is None else 1 if ev else -1
    r = {u: s[u] / (n[u] + 20) for u in n if n[u] >= 40}
    o = sorted(r, key=r.get)
    return {u: sum(i / (len(o) - 1) >= c for c in CUTS) for i, u in enumerate(o)}, r


def prompts(q, marks):
    head = q["cat"].replace("_", " ").title() + (", multiple choice. " if q["mc"] else ", short answer. ")
    return [{"t": round(m / WPS + .06, 2), "k": m, "heard": head + " ".join(q["words"][:m])} for m in marks]


def run(res, Q, f):
    from vod_ready import grade
    from vod_rough import one
    todo = [(Q[int(k)], c) for k, r in res.items() for c in r]
    with ThreadPoolExecutor(22) as ex:
        list(ex.map(lambda a: one(a[0]["cat"], a[1]), todo))
    f.write_text(json.dumps(res)); grade(todo); f.write_text(json.dumps(res))
    print(f.name, "checks", len(todo), "failed", sum("lat" not in c for _, c in todo))


def ask():
    Q, L = load()
    n = collections.Counter(i for _, i, *_ in L)
    pool = sorted(i for i in n if n[i] >= 40); random.Random(3).shuffle(pool)
    f = OUT / "iso.json"
    res = json.loads(f.read_text()) if f.exists() else {str(i): prompts(Q[i], [*range(5, len(Q[i]["words"]), 2), len(Q[i]["words"])]) for i in pool[:150]}
    run(res, Q, f)


def fresh():
    """same level (middle school), written Dec 13 2026 vs official sets published up to 2022"""
    Q = {}
    for x in json.loads((D / "moose-ms.json").read_text())["tournament"]["games"]:
        f = D / f"games/{x['id']}.json"
        for s in (json.loads(f.read_text()).get("scorelog") or []) if f.exists() else ():
            g = D / f"questions/{s['slots'][0]['questionId']}.json"
            q = question(json.loads(g.read_text()).get("question")) if g.exists() else None
            if q:
                Q[int(g.stem)] = {**q, "set": "after cutoff (Dec 2026)"}
    raw = Path.home() / "code/scibowl/nsb-factory/data/raw/isobowl"
    tl = [t["slug"] for t in json.loads((raw / "tournaments.json").read_text()) if "ms" in t["slug"] and "sample-set" in t["slug"]]
    pk = {r["packetId"] for s in tl for r in (lambda t: t.get("tournament", t))(json.loads((raw / f"t/{s}.json").read_text()))["rounds"] if r.get("packetId")}
    for f in (raw / "q").glob("*.json"):
        x = json.loads(f.read_text())
        if x.get("packetId") in pk and x["questionType"] == "tossup":
            q = question(x)
            if q:
                Q[int(f.stem)] = {**q, "set": "old public sets (to 2022)"}
    rnd, pick = random.Random(5), []
    for s in sorted({q["set"] for q in Q.values()}):
        c = sorted(i for i in Q if Q[i]["set"] == s); rnd.shuffle(c); pick += c[:110]
    f = OUT / "fresh.json"
    res = json.loads(f.read_text()) if f.exists() else {str(i): prompts(Q[i], [max(5, round(len(Q[i]["words"]) * z)) for z in (.4, .6, .8, 1)]) for i in pick}
    run(res, Q, f)
    for s in sorted({q["set"] for q in Q.values()}):
        r = [v for k, v in res.items() if Q[int(k)]["set"] == s]
        print(s, len(r), "questions, right after 40/60/80/100% of the words:", [f"{sum(bool(x[j].get('ok')) for x in r) / len(r):.0%}" for j in range(4)],
              "| right when 92%+ sure:", (lambda z: f"{sum(c['ok'] for c in z)}/{len(z)}")([c for x in r for c in x if c.get("p", 0) >= .92 and "ok" in c]))


if __name__ == "__main__":
    if sys.argv[1] != "levels":
        globals()[sys.argv[1]](); sys.exit()
    Q, L = load(); lv, rate = levels(L)
    print(len(Q), "questions,", len(lv), "players")
    for i, nm in enumerate(NAMES):
        x = [(q, w, e) for u, q, w, e in L if lv.get(u) == i]; b = [z for z in x if z[2] is not None]
        pos = sorted(w / len(Q[q]["words"]) for q, w, e in b if e)
        print(f"{nm:9} {sum(v == i for v in lv.values()):4} players | first to buzz (in a room of up to 8) {len(b) / len(x):.0%} | right {sum(z[2] for z in b) / len(b):.0%} | right buzz at median {pos[len(pos) // 2]:.2f}, earliest quarter {pos[len(pos) // 4]:.2f}")
