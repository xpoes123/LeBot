"""Score buzz rules built on the recorded presets (vods/<id>.plan.json). No model calls.
Two ways to buzz: `now` = the latest odds reach T, DELAY after the words arrived; `preset` = a phrase written down at an
earlier check (ready DELAY after that check) is heard, no wait. Otherwise buzz at the known end of the question."""
import collections
import json
import re
import sys
import vod_cuts as C
from vod_bench import outcome

TUNE = ["v0H_vISF2mA", "uEaaddSigZY", "3Dqz8VtjBhY"]
SEEN = ["xocF4fyY55k", "tqBICqbCLVA", "czdBS5bwIQ0"]
NEW = ["8tAr9lY8zuk", "6PeJtR8a22I"]


def norm(s):
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s.lower())
    return " " + re.sub(r"[^a-z0-9.]+", " ", s).replace(". ", " ").strip(" .") + " "


def load(vs, tag=""):
    out = []
    for v in vs:
        qs, ears = C.data(v)
        cuts, plan = (json.load(open(C.HERE / f"vods/{v}.{k}.json")) for k in ("cuts", "plan" + tag))
        out += [(v, q, ears[str(q["n"])]["first"], cuts[str(q["n"])], plan[str(q["n"])]) for q in qs]
    return out


def end_buzz(q, x, cs):
    t, ok = cs[4]["t"], cs[4]["ok"]
    k = C.known_end(q, x)
    if k and (q["end"] is None or k >= q["end"] - q["start"] - .3):
        t = min(t or 99, k)
    return t, ok


def new_words(old, now):
    """What was read since `old`: the transcript revises itself, so skip as many words as `old` had, less one."""
    a, b = norm(old).split(), norm(now).split()
    return " " + " ".join(b[max(0, len(a) - 1):]) + " "


def resolve(q, txt, z):
    """What a preset says when it fires: (text, right?), or None if it must not fire. While choices are being read it means
    "the choice being read now", whatever letter was guessed ahead of time. Otherwise a letter is a blind guess, and an
    answer that only repeats the words just heard is an echo of the question."""
    letter = re.fullmatch(r"\(?[WXYZ]\)?", z["a"].strip()) is not None
    echo = set(norm(z["a"]).split()) <= set(norm(z["hear"]).split())
    if q["mc"]:
        upto = txt[:txt.lower().rfind(z["hear"].lower().split()[0]) + 1 or len(txt)]
        k = next((k for k in (3, 2, 1, 0) if C.choice_at(upto + " x", k) is not None), None)
        if k is not None:
            return f'{z["hear"]} -> {"WXYZ"[k]} (being read)', q["gold"].startswith("WXYZ"[k] + ")") or q["gold"] == "WXYZ"[k]
    if letter or echo:
        return None
    return z["hear"] + " -> " + z["a"], z["ok"]


def buzz(q, x, cs, plan, T=.85, TP=.85, delay=1.0, now=True, preset=True, keep=99, minlen=1):
    end = end_buzz(q, x, cs)
    best = (end[0] or 1e9, end[1], "end", cs[4]["a"])
    for i, c in enumerate(plan):
        if "a" not in c:
            continue
        ready = c["t"] + c.get("lat", delay)
        if ready >= best[0]:
            break
        if now and c["p"] >= T:
            best = (ready, c["ok"], "now", c["a"])
        if preset:
            live = [z for z in c["next"] if z["p"] >= TP and len(norm(z["hear"]).split()) >= minlen and norm(z["hear"]) not in norm(c["heard"])]
            stop = plan[i + keep]["t"] + delay if i + keep < len(plan) else 1e9
            for m in x["heard"] if live else ():
                if m[0] >= min(best[0], stop):
                    break
                if m[0] <= c["t"]:
                    continue
                w = new_words(c["heard"], m[1])
                hit = next((r for z in live if norm(z["hear"]) in w and (r := resolve(q, m[1], z))), None)
                if hit:
                    t = max(m[0], ready)
                    if t < best[0]:
                        best = (t, hit[1], "preset", hit[0])
                    break
    return best


def score(rows, **kw):
    tot, kinds, log = collections.Counter(), collections.Counter(), []
    for v, q, x, cs, plan in rows:
        t, ok, how, what = buzz(q, x, cs, plan, **kw)
        res = {"first": {"buzz": {"t": t} if t < 1e8 else None, "ok": ok}}
        if q.get("reread"):
            c = cs[5]
            res["reread"] = {"buzz": {"t": c["t"]} if c and c["t"] else None, "ok": bool(c and c["ok"])}
        b, h, lab = outcome(q, res)
        tot[v] += b - h
        first = not q["buzzes"] or q["start"] + t < q["buzzes"][0][0]
        if first:
            kinds[how, "right" if ok else "WRONG"] += 1
        log.append((v, q["n"], how, first, ok, b, h, lab, what, q["gold"]))
    return sum(tot.values()) / len(tot), dict(tot), kinds, log


if __name__ == "__main__":
    print(score(load(sys.argv[1:]))[:3])
