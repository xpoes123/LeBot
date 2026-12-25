"""Real opponents: 2026 Stanford / Johns Hopkins / DASONI tossups with every team's word-by-word buzzes.
  levels   how early and how accurately each level of team buzzes
  ask      Sonnet's running answers on a sample of the same questions -> ~/data/lebot/levels/ssb.json (claude -p, no API credit)"""
import collections, csv, json, math, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import vod_cuts as C

ROOT = Path.home() / "code/scibowl/scibowl-org/stats"
SETS = ("stanford-science-bowl", "johns-hopkins-invitational", "dasoni-2")
WPS, OUT = 2.7, Path.home() / "data/lebot/levels/ssb.json"
NAMES = ("weak", "average", "good", "strong", "elite")
CUTS = (.25, .5, .75, .93)
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"\\[a-zA-Z]+\{[^}]*\}|\[[^\]]*\]|[\\${}]", " ", s)).strip()
rd = lambda s, f: list(csv.DictReader(open(ROOT / s / "facts" / f)))


def ratings():
    """Bradley-Terry-style strength from score margins, per event -> {(set, team): percentile}"""
    out = {}
    for s in SETS:
        G = [(g["team_a_name"], g["team_b_name"], int(float(g["team_a_score"] or 0)) - int(float(g["team_b_score"] or 0))) for g in rd(s, "games_buzz.csv")]
        r = collections.defaultdict(float)
        for _ in range(300):
            acc = collections.defaultdict(list)
            for a, b, m in G:
                acc[a].append(m + r[b]); acc[b].append(-m + r[a])
            r = collections.defaultdict(float, {t: .5 * r[t] + .5 * sum(v) / (len(v) + 1) for t, v in acc.items()})
        o = sorted(r, key=r.get)
        out |= {(s, t): i / max(1, len(o) - 1) for i, t in enumerate(o)}
    return out


def load():
    """-> questions {key: {...}}, looks [(key, level, seconds, event: right/wrong/None)] : each team on each tossup up to the first buzz in the room"""
    pct, Q, L = ratings(), {}, []
    for s in SETS:
        for r in rd(s, "questions_meta.csv"):
            if r["question_type"] != "TOSSUP" or r["question_style"] not in ("SHORT_ANSWER", "MULTIPLE_CHOICE"):
                continue
            ans, opt = json.loads(r["correct_answer"]), [clean(x) for x in json.loads(r["options_json"] or "[]")]
            mc = r["question_style"] == "MULTIPLE_CHOICE"
            if not isinstance(ans, str) or mc and (len(opt) != 4 or ans not in "WXYZ"):
                continue
            stem = clean(r["question_text_stripped"]).split()
            w = stem + [x for k, o in zip("WXYZ", opt) for x in [k + ","] + (o + ".").split()] if mc else stem
            Q[r["packet_checksum"], r["question_id"]] = {"set": s, "cat": r["category"], "mc": mc, "words": w, "stem": len(stem), "opt": [len(o.split()) for o in opt],
                                                      "gold": f"{ans}) {opt['WXYZ'.index(ans)]}" if mc else clean(ans)}
        first, team = {}, {t["team_id"]: t["team_name"] for t in rd(s, "buzz_teams.csv")}
        for b in rd(s, "buzzes.csv"):
            k = (b["game_id"], b["packet_checksum"], b["question_id"])
            if k not in first or int(b["attempt_index"]) < int(first[k]["attempt_index"]):
                first[k] = b
        for g in rd(s, "games_buzz.csv"):
            for key, q in Q.items():
                if key[0] != g["packet_checksum"] or q["set"] != s:
                    continue
                b, n = first.get((g["game_id"], *key)), len(q["words"])
                if b is None:
                    at = n + 5 * WPS
                elif b["location_kind"] == "end" or b["is_end"] == "1":
                    at = n + .8 * WPS
                elif b["location_kind"] == "option":
                    i = int(b["option_index"]); at = q["stem"] + sum(q["opt"][:i]) + i + 1 + int(b["word_index"] or 0) + 1
                else:
                    at = int(b["word_index"] or 0) + 1
                for side in "ab":
                    name = g[f"team_{side}_name"]
                    ev = None if b is None or b["team_id"] != g[f"team_{side}_id"] else b["result"] == "correct"
                    L.append((key, sum(pct[s, name] >= c for c in CUTS), min(at, n + 5 * WPS) / WPS, ev, g["game_id"]))
    return Q, L


def table(Q, L):
    print("level     teams-on-tossups | buzzes first | right | wrong interrupts | median point of a right buzz (1.0 = question finished)")
    for i, nm in enumerate(NAMES):
        x = [(k, t, e) for k, l, t, e, _ in L if l == i]
        b = [z for z in x if z[2] is not None]
        pos = sorted(t * WPS / len(Q[k]["words"]) for k, t, e in b if e)
        inter = sum(not e and t * WPS <= len(Q[k]["words"]) for k, t, e in b)
        print(f"{nm:9} {len(x):6} | {len(b) / len(x):.0%} | {sum(e for *_, e in b) / len(b):.0%} | {inter / len(x):.0%} | {pos[len(pos) // 2]:.2f}, earliest quarter {pos[len(pos) // 4]:.2f}")


def ask():
    from vod_ready import grade
    from vod_rough import one
    Q, L = load()
    n = collections.Counter(k for k, *_ in L)
    seen, pool = set(), []
    for k, q in Q.items():
        t = " ".join(q["words"])
        if n[k] >= 14 and t not in seen and 8 <= q["stem"] <= 70:
            seen.add(t); pool.append(k)
    random.Random(7).shuffle(pool)
    res = json.load(open(OUT)) if OUT.exists() else {}
    for k in pool[:150]:
        q = Q[k]
        head = q["cat"].replace("_", " ").title() + (", multiple choice. " if q["mc"] else ", short answer. ")
        res.setdefault("|".join(k), [{"t": round(m / WPS + .06, 2), "k": m, "heard": head + " ".join(q["words"][:m])} for m in [*range(5, len(q["words"]), 2), len(q["words"])]])
    todo = [(Q[tuple(k.split("|"))], c) for k, r in res.items() for c in r]
    with ThreadPoolExecutor(22) as ex:
        list(ex.map(lambda a: one(a[0]["cat"], a[1]), todo))
    OUT.write_text(json.dumps(res))
    grade(todo)
    OUT.write_text(json.dumps(res))
    print("questions", len(res), "checks", len(todo), "failed", sum("lat" not in c for _, c in todo), "| right with the whole question", sum(bool(r[-1].get("ok")) for r in res.values()))


if __name__ == "__main__":
    if sys.argv[1] == "ask":
        ask()
    else:
        Q, L = load(); print(len(Q), "tossups"); table(Q, L)
