"""Build the synced "watch LeBot vs the humans" page from a graded benchmark run.
  python3 vod_page.py v0H_vISF2mA --tag balanced --out page.html
"""
import argparse
import json
from pathlib import Path

from vod_bench import HERE, outcome


def build(vid, tag):
    lab = json.load(open(HERE / f"vods/{vid}.json"))
    res = json.load(open(HERE / f"vods/{vid}.{tag}.results.json"))
    qs, starts = [], [q["start"] for q in lab["tossups"]]
    for i, q in enumerate(lab["tossups"]):
        bot, room, how = outcome(q, res[str(q["n"])])
        passes = []
        for name, r in res[str(q["n"])].items():
            p = q if name == "first" else q["reread"]
            cut = q["buzzes"][0][0] if name == "first" and q["buzzes"] else (p["buzz"][0] if name != "first" else None)
            b = r["buzz"]
            passes.append({
                "start": p["start"], "cut": cut, "ok": r["ok"],
                "buzz": b and {"t": p["start"] + b["t"], "kind": b["kind"], "guess": b["guess"],
                               "answered": p["start"] + b["answered"] if b.get("answered") else None},
                "heard": [[round(p["start"] + t, 2), txt] for t, txt, *_ in r["heard"]],
                "ticks": [[round(p["start"] + t["t"], 2), t["guess"], t["p"], t["T"], t["mode"]] for t in r["ticks"] if "error" not in t]})
        humans = [{"t": t, "team": team, "ok": ok, "said": q["said"][k]} for k, (t, team, ok) in enumerate(q["buzzes"])]
        if q.get("reread"):
            t, team, ok = q["reread"]["buzz"]
            humans.append({"t": t, "team": team, "ok": ok, "said": q["reread"]["said"]})
        # the score moves once everything that decides the question has happened on screen
        ev = [h["t"] + 1.5 for h in humans if h["ok"]] if how.startswith("human") else \
             [(passes[-1] if "rebound" in how else passes[0])["buzz"]["answered"]]
        done = max(ev)
        last = max([done] + [h["t"] + 3 for h in humans] + [q["end"] or 0]) + 4
        nxt = starts[i + 1] if i + 1 < len(starts) else last + 5
        qs.append({"n": q["n"], "cat": q["cat"].replace("_", " & ").title(), "mc": q["mc"], "gold": q["gold"], "note": q["note"],
                   "start": q["start"], "end": q["end"], "done": done, "last": min(last, nxt), "bot": bot, "room": room,
                   "how": how, "passes": passes, "humans": humans})
    data = json.dumps({"vid": vid, "title": lab["title"], "teams": lab["teams"], "qs": qs}, ensure_ascii=False).replace("</", "<\\/")
    return (HERE / "vod.html").read_text().replace("__DATA__", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("vid")
    p.add_argument("--tag", default="balanced")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.out).write_text(build(a.vid, a.tag))
