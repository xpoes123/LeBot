"""How late do words reach the bot? Seconds between a word being spoken (Deepgram's offline word times) and first appearing in a live transcript.  python3 vod_lag.py"""
import difflib, json, re, statistics as st
import vod_bench as B
import vod_nsba as N
nw = lambda s: re.sub(r"\W", "", s.lower())


def lags(q, heard, words):
    """[(lag, is the last word before the end)] for every word that shows up and stays"""
    ref = [w for w in words if w["start"] >= q["start"] - .05]
    out, got = [], set()
    end = q["end"] or q["buzzes"][0][0]
    a = [nw(w["word"]) for w in ref[:140]]
    for t, txt in heard:
        b = [nw(x) for x in txt.split()]
        for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
            for i in range(m.a, m.a + m.size):
                if i not in got and ref[i]["end"] <= end + .05:
                    got.add(i); out.append((t - (ref[i]["end"] - q["start"]), i + 1 < len(ref) and ref[i + 1]["start"] - q["start"] > end - q["start"] - .05))
    return out


def show(name, x):
    l = sorted(a for a, _ in x); z = [a for a, last in x if last]
    print(f"{name:28} words {len(l)} median {st.median(l):.2f} s, 90th {l[int(.9 * len(l))]:.2f} | last word of the question: median {st.median(z):.2f} s, 90th {sorted(z)[int(.9 * len(z))]:.2f} ({len(z)})")


if __name__ == "__main__":
    live, rec, nova = [], [], []
    for v in ("PG1B47M-ZJ0", "7V2sxvkgr4Y", "L54LJ48LI54"):
        W = json.load(open(B.AUDIO / f"{v}.dg.json"))["results"]["channels"][0]["alternatives"][0]["words"]
        F, R = json.load(open(N.F(v, "flux"))), json.load(open(f"vods/{v}.odds-sonnet-play1.5.results.json"))
        for q in N.QS(v):
            live += lags(q, R[str(q["n"])]["first"]["heard"], W)
            if f"{q['n']}|first" in F:
                rec += lags(q, [h[:2] for h in F[f"{q['n']}|first"]], W)
    show("Flux through /play (live)", live); show("Flux recorded (direct)", rec)
    for v in ("8tAr9lY8zuk", "6PeJtR8a22I", "pzFvU09-qNQ", "xBDoz923OHg"):
        W = json.load(open(B.AUDIO / f"{v}.dg.json"))["results"]["channels"][0]["alternatives"][0]["words"]
        E = json.load(open(f"vods/{v}.ears.results.json"))
        for q in N.QS(v):
            if str(q["n"]) in E:
                nova += lags(q, [h[:2] for h in E[str(q["n"])]["first"]["heard"]], W)
    show("nova-3 through /listen", nova)
