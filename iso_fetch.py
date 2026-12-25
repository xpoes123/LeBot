"""Public ISOBowl tournament logs -> ~/data/lebot/isobowl (never committed: they hold students' names). Resumable, 3 at a time."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

D, API = Path.home() / "data/lebot/isobowl", "https://isobowl.com/api"
HS = ["lexington-online-science-tournament-3", "icsbt-3", "smh-2026", "moose-ms", "isobowl-invitational-tournament"]      # the ones with question text and word positions


def get(url, f):
    if f.exists():
        return json.loads(f.read_text())
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; research script)"}), timeout=25) as r:
                d = json.load(r)
            f.write_text(json.dumps(d))
            time.sleep(.1)
            return d
        except Exception as e:
            err = e
            time.sleep(2 * (k + 1))
    return {"error": repr(err)}


if __name__ == "__main__":
    jobs, qs = [], set()
    for s in HS:
        t = get(f"{API}/tournaments/{s}", D / f"{s}.json")["tournament"]
        jobs += [(s, g["id"]) for g in t["games"] if g.get("sourceMatchId")]
    with ThreadPoolExecutor(3) as ex:
        logs = list(ex.map(lambda j: get(f"{API}/tournaments/{j[0]}/games/{j[1]}/scorelog", D / f"games/{j[1]}.json"), jobs))
        bad = sum("error" in x for x in logs)
        for (s, _), x in zip(jobs, logs):
            if s in HS[:int(sys.argv[1]) if len(sys.argv) > 1 else 4]:
                qs |= {sl["questionId"] for q in x.get("scorelog") or [] for sl in q["slots"] if sl["role"] == "tossup" and sl["questionId"] and not sl.get("visual")}
        Q = list(ex.map(lambda i: get(f"{API}/questions/{i}", D / f"questions/{i}.json"), sorted(qs)))
    print(len(jobs), "games, failed", bad, "| questions", len(Q), "failed", sum("error" in q for q in Q))
    print(json.dumps(Q[0])[:1200])
