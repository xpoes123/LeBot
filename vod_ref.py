"""The printed question behind each recorded tossup, matched in the question bank -> ~/data/lebot/refs.json {video: {n: [bank ids], "text": ...}}.
Used to score transcription against the real words, and to keep those questions OUT of any dictionary built from the bank.   python3 vod_ref.py"""
import collections, json, math, os, re, sys
import vod_bench as B
import vod_cuts as C

BANK = os.path.expanduser("~/code/scibowl/nsb-factory/data/corpus.jsonl")
OUT = os.path.expanduser("~/data/lebot/refs.json")
NSBA = ("7V2sxvkgr4Y", "Dr0TMJThSLE", "Llv9yADVLGU", "Hj7e3SmjrBU", "ne22Z4u0z8U", "L54LJ48LI54", "PG1B47M-ZJ0", "KsFIvkc0UKE", "zQ1NCAQNXsA", "xZ3f6cYMoYw")
toks = lambda s: re.findall(r"[a-z]+", s.lower())


def bank():
    return [json.loads(l) for l in open(BANK)]


def text(r):
    c = r["choices"]
    c = list(c.items()) if isinstance(c, dict) else [(x.get("label", ""), x.get("text", "")) if isinstance(x, dict) else ("", str(x)) for x in c or []]
    return " ".join([r["stem"] or "", *(f"{a}) {b}" for a, b in c)])


def main():
    R = bank(); bags = [set(toks(text(r))) for r in R]
    df = collections.Counter(w for b in bags for w in b); idf = {w: math.log(len(R) / n) for w, n in df.items()}
    post = collections.defaultdict(list)
    for i, b in enumerate(bags):
        for w in b:
            if df[w] < 3000: post[w].append(i)
    out = {}
    for f in sorted(C.HERE.glob("vods/*.json")):
        v = f.name[:-5]
        if "." in v or not (B.AUDIO / f"{v}.dg.json").exists(): continue
        W = json.load(open(B.AUDIO / f"{v}.dg.json"))["results"]["channels"][0]["alternatives"][0]["words"]
        out[v] = {}
        for q in json.load(open(f))["tossups"]:
            stop = q["end"] or q["buzzes"][0][0]
            heard = " ".join(w["word"] for w in W if q["start"] <= w["start"] and w["end"] <= stop + .3)
            if q.get("reread"): heard += " " + " ".join(w["word"] for w in W if q["reread"]["start"] <= w["start"] and w["end"] <= (q["reread"]["end"] or q["reread"]["start"] + 25))
            h = set(toks(heard)); tot = sum(idf.get(w, 0) for w in h if w in idf) or 1; s = collections.Counter()
            for w in h:
                for i in post.get(w, ()): s[i] += idf[w]
            hit = [(i, x / tot) for i, x in s.most_common(8)]
            ids = [R[i]["id"] for i, x in hit if x > .55]
            out[v][q["n"]] = {"ids": ids, "score": round(hit[0][1], 2) if hit else 0, "text": text(R[hit[0][0]]) if ids else None, "src": R[hit[0][0]]["source"] if ids else None, "heard": heard}
        x = list(out[v].values()); print(v, f"{sum(bool(z['ids']) for z in x)}/{len(x)}", collections.Counter(z["src"] for z in x).most_common(2))
    json.dump(out, open(OUT, "w"), ensure_ascii=False)
    for n, z in list(out["ne22Z4u0z8U"].items())[:20]: print(n, z["score"], (z["text"] or "-")[:70], "|", z["heard"][:70])


if __name__ == "__main__":
    main()
