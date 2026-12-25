"""Hint words for the transcriber (Flux takes ~500 tokens of them and lets us swap the list mid-question).
Start: the words of the question format. After that: rare words from the bank questions most like what has been heard so far.
  <python with wordfreq> ears.py build     (question bank -> ears.npz; leaves out every source a benchmark match was read from)
  python3 ears.py                          (self-check)"""
import collections, json, re, sys
from pathlib import Path
import numpy as np

FORMAT = ["multiple choice", "short answer", "toss-up", "Biology", "Chemistry", "Physics", "Math", "Earth and Space", "Energy", "W", "X", "Y", "Z"]
SUBJECT = {"biology": "BIOLOGY", "chemistry": "CHEMISTRY", "physics": "PHYSICS", "math": "MATH", "earth and space": "EARTH_SPACE", "energy": "ENERGY"}
CATS = [*SUBJECT.values()]
FILE = Path(__file__).with_name("ears.npz")
word = lambda s: re.findall(r"[a-z][a-z'-]*[a-z]", s.lower().replace("’", "'"))
cost = lambda w: 1 + len(w) // 4          # rough tokens in a hint; the documented limit is 500 for the list
N, BUDGET = 40, 330


STOP = {"the", "a", "an", "of", "and", "to", "is", "it"}
bare = lambda s: frozenset(re.findall(r"[a-z0-9.+/-]*[a-z0-9]", re.sub(r"\(.*?\)|^\W*[wxyz]\W+", " ", str(s).lower()))) - STOP


def same(a, b):
    """two answers in words, near enough the same (both as bare())"""
    return bool(a and b) and len(a & b) / max(len(a), len(b)) >= .67


def value(r):
    """the answer in words, also when the bank only has the letter"""
    a, c = str(r["answer"] or ""), r["choices"]
    if c and re.fullmatch(r"\W*[WXYZwxyz]\W*", a):
        c = {str(x.get("label", "")).lower(): x.get("text", "") for x in c} if isinstance(c, list) and isinstance(c[0], dict) else {k.lower(): v for k, v in c.items()} if isinstance(c, dict) else dict(zip("wxyz", c))
        return str(c.get(re.sub(r"\W", "", a).lower(), a))
    return a


def build():
    from wordfreq import zipf_frequency
    import vod_ref as F
    refs = json.load(open(F.OUT))
    seen = {i for q in refs.values() for z in q.values() for i in z["ids"]}
    R = F.bank(); by = {r["id"]: r for r in R}
    bad = {by[i]["source"] for i in seen}
    bad |= set(json.load(open(F.OUT.replace("refs", "leaks"))))       # sources of the text benchmarks (vod_recall.py)
    R = [r for r in R if r["id"] not in seen and r["source"] not in bad and "nsba" not in (r["source"] or "").lower()]
    docs, cat, src, ans, had = [], [], [], [], set()
    for r in R:
        t = re.sub(r"\\[a-zA-Z]+", " ", F.text(r) + " " + (r["answer"] or "")); k = " ".join(word(t))
        if k not in had:
            had.add(k); docs.append({w for w in word(t) if zipf_frequency(w, "en") < 4.6 and len(w) > 2}); cat.append(SUBJECT.get(r["subject"], "")); src.append(r["source"]); ans.append(value(r)[:60])
    df = collections.Counter(w for d in docs for w in d)
    where = collections.defaultdict(set)
    for d, x in zip(docs, src):
        for w in d:
            where[w].add(x)
    vocab = sorted(w for w, n in df.items() if n >= 3 and len(where[w]) >= 2)       # one source only: names of its writers, typos
    ix = {w: i for i, w in enumerate(vocab)}
    rows = [sorted(ix[w] for w in d if w in ix) for d in docs]
    np.savez_compressed(FILE, ans=np.array(ans), vocab=np.array(vocab), z=np.array([zipf_frequency(w, "en") for w in vocab], np.float32), cat=np.array([CATS.index(c) if c else -1 for c in cat], np.int8),
                        flat=np.concatenate([np.array(r, np.int32) for r in rows]), ptr=np.cumsum([0, *map(len, rows)]).astype(np.int32))
    print(len(docs), "questions,", len(vocab), "words,", FILE.stat().st_size // 1024, "KB, left out sources:", sorted(bad))


class Hints:
    def __init__(self, file=FILE):
        d = np.load(file)
        self.vocab, self.flat, self.ptr, self.cat = d["vocab"].tolist(), d["flat"], d["ptr"], d["cat"]
        self.ans, self.last = [bare(a) for a in d["ans"].tolist()], ("", None)
        self.ix = {w: i for i, w in enumerate(self.vocab)}
        self.doc = np.repeat(np.arange(len(self.cat)), np.diff(self.ptr))
        df = np.bincount(self.flat, minlength=len(self.vocab))
        self.idf = np.log(len(self.cat) / df).astype(np.float32)
        self.rare = np.clip(4.2 - d["z"], 0, 2.5)          # a word the transcriber already knows from everyday English needs no hint
        order = np.argsort(self.flat, kind="stable")
        self.post, self.pp = self.doc[order], np.concatenate([[0], np.cumsum(df)])
        self.fixed = {c: self.pick(np.bincount(self.flat[self.cat[self.doc] == i], minlength=len(self.vocab)) ** .5 * self.rare, ()) for i, c in enumerate(CATS)}

    def pick(self, score, heard, n=N, budget=BUDGET):
        out = []
        for i in np.argsort(-score)[:n * 3]:
            w = self.vocab[i]
            if score[i] <= 0 or len(out) >= n or budget < cost(w):
                break
            if w not in heard and w.rstrip("s") not in heard:
                out.append(w); budget -= cost(w)
        return out

    def near(self, text, cat=None, n=40):
        """-> (the n bank questions most like the text, their weights), or None"""
        if self.last[0] != (text, cat):
            k, got = [self.ix[w] for w in set(word(text)) if w in self.ix], None
            if k:
                s = np.zeros(len(self.cat), np.float32)
                for i in k:
                    s[self.post[self.pp[i]:self.pp[i + 1]]] += self.idf[i]
                if cat in CATS:
                    s[self.cat != CATS.index(cat)] *= .5
                top = np.argpartition(-s, n)[:n]; top = top[np.argsort(-s[top])]
                got = top, s[top] / sum(self.idf[i] for i in k)
            self.last = (text, cat), got
        return self.last[1]

    def agree(self, answer, text, cat=None, n=15):
        """-> (share of the most similar old questions with this answer, weighted; likeness of the closest one that has it)"""
        z, a = self.near(text, cat), bare(answer)
        if not z or not a:
            return 0.0, 0.0
        top, w = z[0][:n], z[1][:n]
        hit = np.array([same(a, self.ans[d]) for d in top])
        return float((w * hit).sum() / (w.sum() + 1e-6)), float((w * hit).max())

    def words(self, text, cat=None, smart=True):
        """hint words for the rest of a question that has started with text"""
        heard = set(word(text))
        k = [self.ix[w] for w in heard if w in self.ix]
        fixed = self.fixed.get(cat, [])
        if not smart or not k:
            return fixed
        top, s = self.near(text, cat)
        score = np.zeros(len(self.vocab), np.float32)
        for d, x in zip(top, s):
            score[self.flat[self.ptr[d]:self.ptr[d + 1]]] += x
        near = self.pick(score * self.rare, heard)
        return near + [w for w in fixed if w not in near][:max(0, N - len(near))]


if __name__ == "__main__":
    if "build" in sys.argv:
        build()
    import time
    h = Hints()
    for x, c in (("Earth and Space, multiple choice. Lahars, which are caused by volcanoes, are a type of mass wasting", "EARTH_SPACE"), ("Chemistry. A solution of ethanol and water forms a azeotrope", "CHEMISTRY"), ("Biology, short answer. What name is given to the specialized cotyledon in", "BIOLOGY")):
        t = time.perf_counter(); w = h.words(x, c); ms = (time.perf_counter() - t) * 1000
        assert 10 < len(w) <= N and sum(map(cost, w)) <= 500 and ms < 100
        print(round(ms, 1), "ms", w)
    assert h.agree("Raoult's law", "What law does an azeotrope deviate from, vapor pressure of an ideal solution", "CHEMISTRY")[0] > 0 == h.agree("Newton", "What law does an azeotrope deviate from", "CHEMISTRY")[0]
    print({c: w[:12] for c, w in h.fixed.items()})
