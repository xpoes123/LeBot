"""Memorised questions: at every recorded check, do the most similar bank questions already hold the answer? Compared with what Opus 5 / Sonnet said at that moment.
Test events are removed from the bank by source.   python3 vod_recall.py"""
import collections, json, re, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
ARGS, sys.argv = sys.argv[1:], ["x"]
import vod_early as E, vod_ref as F, vod_terse as T
from vod_dense import HEAD

norm = lambda s: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\(.*?\)|^[wxyz]\)", "", str(s).lower())).strip()
def same(a, b):
    a, b = set(norm(a).split()) - {"the", "a", "an", "of"}, set(norm(b).split()) - {"the", "a", "an", "of"}
    return bool(a and b) and (a == b or len(a & b) / max(len(a), len(b)) >= .67)

R = [r for r in F.bank() if r["stem"] and r["answer"]]
V = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, dtype=np.float32)
M = V.fit_transform([r["stem"] for r in R]).tocsr()
src = np.array([str(r["source"]) for r in R])
def value(r):
    a, c = r["answer"], r["choices"]
    if c and re.fullmatch(r"\W*[WXYZwxyz]\W*", a or ""):
        c = {str(x.get("label", "")).lower(): x.get("text", "") for x in c} if isinstance(c, list) and c and isinstance(c[0], dict) else {k.lower(): v for k, v in c.items()} if isinstance(c, dict) else dict(zip("wxyz", c))
        return str(c.get(a.strip(" ()").lower(), a))
    return a
ans = [value(r) for r in R]

LEAKS = set()
for s in ("iso", "ssb", "nsba4"):
    Q, P, Z = T.questions(s), json.loads((T.LV / f"{s}.json").read_text()), json.loads(T.dst(s).read_text())
    ks = [k for k in P if P[k]]
    full = [" ".join(Q[k]["words"]) if "words" in Q[k] else max((c["heard"] for c in P[k]), key=len) for k in ks]
    S = (V.transform([HEAD.sub("", x) for x in full]) @ M.T).toarray()
    leak = collections.Counter(src[S[i].argmax()] for i in range(len(ks)) if S[i].max() > .75)
    bad = {x for x, n in leak.items() if n >= 3}
    LEAKS |= bad
    if "leaks" in ARGS:
        print(s, leak.most_common(8)); continue
    ok = ~np.isin(src, list(bad)); S[:, ~ok] = 0
    print(f"\n{s}: {len(ks)} tossups; test events found in the bank and removed: {dict(leak.most_common(5))}; bank left {ok.sum()}")
    print("  closest remaining question, similarity >.75:", (S.max(1) > .75).sum(), "| >.5:", (S.max(1) > .5).sum(), "| >.35:", (S.max(1) > .35).sum())
    rows = []
    for i, k in enumerate(ks):
        cs = [c for c in Z[k] if "ok" in c.get("o", {})]
        if not cs: continue
        X = (V.transform([HEAD.sub("", c["heard"]) for c in cs]) @ M.T).toarray(); X[:, ~ok] = 0
        n = len(full[i].split())
        gold = Q[k]["gold"]
        for c, x in zip(cs, X):
            top = np.argsort(-x)[:10]; vote = collections.defaultdict(float)
            for j in top: vote[norm(ans[j])] += x[j] ** 2
            a = ans[top[0]]; a5 = max(vote, key=vote.get)
            rows.append((k, len(c["heard"].split()) / n, float(x[top[0]]), same(a, gold), same(a5, gold), any(same(ans[j], gold) for j in top), c["o"]["ok"], c["o"]["p"], a, gold, c["o"]["a"], any(same(ans[j], c["o"]["a"]) for j in top)))
    A = np.array([r[1:8] for r in rows], float)
    for lo, hi in ((0, .5), (.5, .8), (.8, 1.2)):
        m = (A[:, 0] >= lo) & (A[:, 0] < hi)
        print(f"  {lo:.0%}-{hi:.0%} of the words: closest question has the answer {A[m, 2].mean():.1%} | in the top ten {A[m, 4].mean():.1%} | Opus 5 right {A[m, 5].mean():.1%} | old question right and Opus wrong {((A[m, 2] > 0) & (A[m, 5] == 0)).mean():.1%}")
    for th in (.4, .5, .6, .7):
        m = A[:, 1] >= th; print(f"  similarity >= {th}: {m.sum()} moments in {len({r[0] for r, y in zip(rows, m) if y})} questions, right {A[m, 2].mean() if m.sum() else 0:.0%}")
    agree = np.array([r[11] for r in rows])
    for lo, hi in ((.5, .8), (.8, .92), (.92, 1.01)):
        m = (A[:, 6] >= lo) & (A[:, 6] < hi)
        print(f"  Opus {lo:.0%}-{hi:.0%} sure: right {A[m & agree, 5].mean():.0%} of {(m & agree).sum()} when a similar old question has its answer, {A[m & ~agree, 5].mean():.0%} of {(m & ~agree).sum()} when none does")
    for r in [r for r in rows if r[3] and not r[6] and r[2] > .3][:6]: print("   e.g.", f"{r[1]:.0%} sim {r[2]:.2f} old: {r[8]!r} gold {r[9]!r} Opus {r[10]!r}")
json.dump(sorted(map(str, LEAKS)), open(F.OUT.replace("refs", "leaks"), "w"))
