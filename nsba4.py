"""NSBA 4 (2026, 14 teams of top players): every room's exact buzz word on 239 tossups vs LeBot reading the same text at 2.7 words a second.
  python3 nsba4.py fetch | ask     data stays in ~/data (player names)"""
import collections, csv, json, re, sys
from pathlib import Path
import iso_fetch as F
import iso_levels as I

NS = Path.home() / "code/scibowl/nsba/data"
OUT = I.OUT / "nsba4.json"


def buzzes():
    out = collections.defaultdict(dict)                 # question -> room -> [(words heard, right, player, team)]
    for r in csv.DictReader(open(NS / "processed/nsba4_match_buzzes.csv")):
        out[r["question_id"]].setdefault(r["match_id"], []).append((int(r["buzz_word_index"]), r["outcome"] == "correct", r["user_id"], r["team_handle"]))
    return out


def questions():
    Q = {}
    for i in buzzes():
        f = NS / f"raw/games/questions/{i}.json"
        f = f if f.exists() else F.D / f"questions/{i}.json"
        q = json.loads(f.read_text()).get("question") if f.exists() else None
        if not q or q.get("imageUrl"):
            continue
        mc, opt = q["answerType"] == "multiple_choice", [q.get("choice" + k) or "" for k in "WXYZ"]
        if mc and not all(opt):
            continue
        k = str(q.get("correctChoice"))[:1].upper()
        stem = q["questionText"].split()                 # raw words, so buzz positions line up; cleaned only when shown to the model
        gold = f"{k}) {I.clean(opt['WXYZ'.index(k)])}" if mc else (q["answerText"] or "") + (f" (accept: {q['accept']})" if q.get("accept") else "")
        if q.get("possibleChoices"):
            gold += f"   [items: {q['possibleChoices']}]"
        Q[i] = {"cat": q["subject"].upper(), "mc": mc, "stem": len(stem), "type": q["answerType"], "gold": gold, "round": q.get("roundNumber"),
                "words": stem + [x for a, o in zip("WXYZ", opt) for x in [a + ","] + (o + ".").split()] if mc else stem}
    return Q


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        from concurrent.futures import ThreadPoolExecutor
        miss = [i for i in buzzes() if not (NS / f"raw/games/questions/{i}.json").exists()]
        with ThreadPoolExecutor(3) as ex:
            r = list(ex.map(lambda i: F.get(f"{F.API}/questions/{i}", F.D / f"questions/{i}.json"), miss))
        print("fetched", len(r), "failed", sum("error" in x for x in r))
        Q, B = questions(), buzzes()
        off = [(i, len(q["words"]), max(b[0] for r in B[i].values() for b in r)) for i, q in Q.items() if max(b[0] for r in B[i].values() for b in r) > len(q["words"])]
        print(len(Q), "usable", collections.Counter(q["type"] for q in Q.values()), "| buzz index past the end:", off[:8], len(off), "| words to read", sum(len(q["words"]) for q in Q.values()))
    else:
        Q = questions()
        res = json.loads(OUT.read_text()) if OUT.exists() else {}
        for i, q in Q.items():
            if i not in res:
                n = len(q["words"]); p = I.prompts(q, [*range(5, n, 2), n])
                for c in p:
                    c["heard"] = c["heard"].split(". ", 1)[0] + ". " + I.clean(" ".join(q["words"][:c["k"]]))
                res[i] = p
        I.run(res, {int(k): q for k, q in Q.items()}, OUT)
