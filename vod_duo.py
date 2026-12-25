"""Build the "watch Sonnet and Opus play the humans" page from a graded vod_odds.py run.
  python3 vod_duo.py <id> --out page.html"""
import argparse
import json
from pathlib import Path

import odds
import vod_odds as V
from vod_bench import HERE


def build(vid):
    lab = json.load(open(HERE / f"vods/{vid}.json"))
    res = [json.load(open(HERE / f"vods/{vid}.odds-{b}.results.json")) for b in V.BRAINS]
    bon = json.load(open(HERE / f"vods/{vid}.odds-bonus.json"))
    pts = [{r["n"]: r for r in rows} for rows in V.score(vid).values()]
    qs = []
    for i, q in enumerate(lab["tossups"]):
        n = str(q["n"])
        humans = [{"t": h[0], "ok": h[2]} for h in q["buzzes"]]
        if q.get("reread") and q["reread"].get("buzz"):
            humans.append({"t": q["reread"]["buzz"][0], "ok": q["reread"]["buzz"][2]})
        bots = []
        for k, R in enumerate(res):
            r, ps = pts[k][q["n"]], []
            for name, x in R[n].items():
                p = q if name == "first" else q["reread"]
                cut = (q["buzzes"][0][0] if q["buzzes"] else None) if name == "first" else (p.get("buzz") or [None])[0]
                z, at = x["buzz"], p["start"]
                ps.append({"start": at, "cut": cut, "ok": x["ok"],
                           "buzz": z and {"t": at + z["t"], "kind": z["kind"], "guess": z["guess"], "p": z.get("p", 0),
                                          "answered": at + z["answered"] if z.get("answered") else None},
                           "heard": [[round(at + h[0], 2), h[1]] for h in x["heard"]] if k == 0 else [],
                           "ticks": sorted([round(at + t["t"], 2), t["guess"], t["p"], t["T"]] for t in x["ticks"] if "error" not in t)})
            b1 = (ps[-1] if "rebound" in r["how"] and len(ps) > 1 else ps[0])["buzz"]
            right = [h["t"] + 1.5 for h in humans if h["ok"]]
            done = max(right) if r["how"].startswith("human") and right else (b1 and (b1["answered"] or b1["t"])) or q["start"] + 10
            if "wrong" in r["how"] and right:
                done = max(done, *right)
            bots.append({"passes": ps, "how": r["how"], "won": V.won(r["how"]), "pts": r["bot"], "room": r["room"], "bb": r["bbonus"], "hb": r["hbonus"], "done": done})
        over = max([b["done"] for b in bots] + [h["t"] + 1.5 for h in humans])
        z = bon.get(n)
        last = max([over] + [h["t"] + 3 for h in humans] + [q["end"] or 0]) + 3
        qs.append({"n": q["n"], "cat": q["cat"].replace("_", " & ").title(), "mc": q["mc"], "gold": q["gold"], "start": q["start"], "over": over,
                   "last": last, "humans": humans, "bots": bots,
                   "bonus": z and {"start": z["start"], "end": z["end"], "question": z["question"], "correct": z["correct"], "human": z["human"],
                                   "bots": [z.get(b) and {"a": z[b]["a"], "ok": z[b]["ok"], "s": z[b]["ms"] / 1000} for b in V.BRAINS]}})
    data = json.dumps({"vid": vid, "bars": [odds.BRAINS[b][1] for b in V.BRAINS], "qs": qs}, ensure_ascii=False).replace("</", "<\\/")
    return (HERE / "vod_duo.html").read_text().replace("__DATA__", data).replace("__NOBONUS__", str(sum(not q["bonus"] for q in qs)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("vid")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.out).write_text(build(a.vid))
