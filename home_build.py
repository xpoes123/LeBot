"""Put a graded replay into home.html: rewrites its `const D=` line (and `const VOICE=` with --voice).
  python3 home_build.py                          # match data only
  python3 home_build.py --voice DIR              # also embed DIR/<name>.mp3, see CLIPS
Reads vods/<id>.json (labels), .odds-sonnet-play1.5.results.json (the /play replay) and .notes.json
(what the students said and one note per tossup). outcome() is the scorer from vod_bench.py (branch moonshot)."""
import argparse
import base64
import json
from pathlib import Path

HERE = Path(__file__).parent
VID = "rNc2Kflrm9k"
ROUNDS = ((8, 1), (9, 23))      # (round, first tossup number)
CLIPS = {"W": "w", "X": "x", "Y": "y", "SNARE proteins": "snare", "Gondwana": "gondwana", "0 ohms": "ohms",
         "y - 2y = -y": "minusy", "energy": "energy", "van der Waals forces": "vdw", "haplodiploidy": "haplo",
         "1, 2, 3": "123", "Commutator": "comm", "3, 1, 2": "312", "7": "7", "Hydrogen": "hydrogen",
         "Syngas (synthesis gas)": "syngas", "Josephson junction": "josephson", "1 and 2": "12",
         "Intertropical Convergence Zone (ITCZ)": "itcz", "78": "78", "Chandra": "chandra", "Facial": "facial",
         "120": "120", "1 and 3": "13", "clathrin": "clathrin", "Pluto and Charon": "pluto"}


def outcome(q, res):
    """-> (points for the bot, points for the room, label). +4 correct, -4 (to the other side) for a wrong interrupt."""
    b = res["first"]["buzz"]
    room = [(t, ok) for t, _team, ok in q["buzzes"]]
    t_bot = q["start"] + b["t"] if b else float("inf")
    ok = bool(b and res["first"].get("ok"))
    if q["buzzes"] and t_bot >= room[0][0]:            # a human was first
        if room[0][1]:
            return 0, 4, "human first"
        if q.get("reread"):                            # wrong interrupt: the bot hears the whole question again
            r, h = res["reread"], q["reread"].get("buzz")
            rb = r["buzz"]
            t2 = q["reread"]["start"] + rb["t"] if rb else float("inf")
            pen = 4 if q["end"] is None else 0
            if h and t2 >= h[0] and h[2]:
                return pen, 4, "human first (rebound)"
            if r.get("ok"):
                return pen + 4, 0, "bot (rebound)"
            return pen, 4 if h and h[2] else 0, "bot wrong on rebound"
        if len(room) > 1 and room[1][1] and t_bot >= room[1][0]:
            return 0, 4, "human first (rebound)"
        return (4, 0, "bot (rebound)") if ok else (0, 4 if len(room) > 1 and room[1][1] else 0, "bot wrong on rebound")
    if ok:
        return 4, 0, "bot first" if q["buzzes"] else "bot only"
    interrupt = b and (q["end"] is None or t_bot < q["end"])
    human_gets = any(r[1] for r in room) or bool(q.get("reread") and q["reread"]["buzz"][2])
    return 0, (4 if interrupt else 0) + (4 if human_gets else 0), "bot wrong" + (" interrupt" if interrupt else "")


def build():
    lab, res, notes = (json.load(open(HERE / f"vods/{VID}.{x}")) for x in
                       ("json", "odds-sonnet-play1.5.results.json", "notes.json"))
    qs, starts = [], [q["start"] for q in lab["tossups"]]
    for i, q in enumerate(lab["tossups"]):
        n = q["n"]
        bot, room, how = outcome(q, res[str(n)])
        heard_again = how.startswith("human") or "rebound" in how    # otherwise LeBot never got the re-read
        humans = [{"t": t, "team": team, "ok": ok} for t, team, ok in q["buzzes"]]
        if q.get("reread"):
            humans.append(dict(zip(("t", "team", "ok"), q["reread"]["buzz"])))
        for h, said in zip(humans, notes[str(n)]["said"], strict=True):
            h["said"] = said
        passes = []
        for name, r in res[str(n)].items():
            if name == "reread" and not heard_again:
                continue
            p = q if name == "first" else q["reread"]
            s, b = p["start"], r["buzz"]
            cut = (q["buzzes"][0][0] if q["buzzes"] else None) if name == "first" else p["buzz"][0]
            until = min(cut or 1e9, s + b["t"] if b else 1e9)        # nothing after this is shown
            passes.append({
                "start": s, "cut": cut, "ok": r.get("ok"),
                "buzz": b and {"t": round(s + b["t"], 2), "kind": b["kind"], "guess": b["guess"], "p": b["p"],
                               "answered": round(s + b["answered"], 2) if b.get("answered") else None},
                "heard": [[round(s + t, 2), txt] for t, txt, *_ in r["heard"] if s + t <= until + 1.5],
                "ticks": sorted([round(s + t["t"], 2), t["guess"], t["p"]] for t in r["ticks"]
                                if "guess" in t and s + t["t"] <= until + .05)})
        # the score moves once everything that decides the question has happened on screen
        ev = [h["t"] + 1.5 for h in humans if h["ok"]] if how.startswith("human") else \
             [(passes[-1] if "rebound" in how else passes[0])["buzz"]["answered"]]
        done = max(ev)
        last = max([done] + [h["t"] + 3 for h in humans] + [q["end"] or 0]) + 4
        rnd, first = [r for r in ROUNDS if n >= r[1]][-1]
        qs.append({"n": n, "round": rnd, "rn": n - first + 1, "cat": q["cat"].replace("_", " & ").title(),
                   "mc": q["mc"], "gold": q["gold"], "note": notes[str(n)]["note"], "start": q["start"],
                   "end": q["end"], "done": done, "last": min(last, starts[i + 1] if i + 1 < len(starts) else last),
                   "bot": bot, "room": room, "how": how, "passes": passes, "humans": humans})
    return {"vid": VID, "teams": lab["teams"], "qs": qs}


def embed(html, name, value):
    lines = html.split("\n")
    i, = [i for i, x in enumerate(lines) if x.startswith(f"const {name}=")]
    lines[i] = f"const {name}=" + json.dumps(value, ensure_ascii=False).replace("</", "<\\/") + ";"
    return "\n".join(lines)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--voice", type=Path)
    a = a.parse_args()
    D = build()
    page = embed((HERE / "home.html").read_text(), "D", D)
    if a.voice:
        page = embed(page, "VOICE", {g: "data:audio/mpeg;base64," + base64.b64encode((a.voice / f"{f}.mp3").read_bytes()).decode()
                                     for g, f in CLIPS.items()})
    (HERE / "home.html").write_text(page)
    tally = lambda qs: (sum(q["bot"] for q in qs), sum(q["room"] for q in qs))
    assert tally(D["qs"]) == (124, 96)          # the numbers written into the page's copy
    hows = [q["how"] for q in D["qs"]]
    print("LeBot vs both teams", tally(D["qs"]), {r: tally([q for q in D["qs"] if q["round"] == r]) for r, _ in ROUNDS})
    print({h: hows.count(h) for h in set(hows)})
