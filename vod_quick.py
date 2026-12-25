"""Which call answers fastest after a buzz without getting worse? The same 300 moments, four ways, interleaved so load is equal. claude -p."""
import json, random
from concurrent.futures import ThreadPoolExecutor
import vod_nsba as N, vod_ready as R
from vod_quick_call import WAYS, one

pool = [(q, c["heard"]) for v in ("7V2sxvkgr4Y", "L54LJ48LI54", "PG1B47M-ZJ0", "6PeJtR8a22I", "pzFvU09-qNQ") for P in [json.load(open(N.F(v, "odds-flux")))]
        for q in N.QS(v) for k, cs in P.items() if k in (str(q["n"]), f"{q['n']}|first") for c in cs]
rnd = random.Random(1); pick = rnd.sample(pool, 300)
jobs = [(w, q, h, {"heard": h}) for q, h in pick for w in WAYS]
with ThreadPoolExecutor(24) as ex:
    list(ex.map(one, jobs))
R.grade([(q, c) for _, q, _, c in jobs])
for w in WAYS:
    cs = [c for x, _, _, c in jobs if x == w]; z = [c for c in cs if "lat" in c]; l = sorted(c["lat"] for c in z); s = [c for c in z if c["p"] >= .92]
    if not z:
        print(w, "all failed", cs[0].get("err")); continue
    print(f"{w:13} failed {len(cs) - len(z):3} | median {l[len(l) // 2]:.2f} s, 90th {l[int(.9 * len(l))]:.2f} | inside 1.5 s {sum(x <= 1.5 for x in l) / len(l):.0%} | right {sum(bool(c.get('ok')) for c in z) / len(z):.0%} | right and inside 1.5 s "
          f"{sum(bool(c.get('ok')) and c['lat'] <= 1.5 for c in z) / len(z):.0%} | sure {len(s)}, right {sum(bool(c.get('ok')) for c in s)} | tokens {sorted(c['out'] for c in z)[len(z) // 2]} | {z[0]['model']}")
(N.C.HERE / "vods/quick.json").write_text(json.dumps([[w, q["gold"], c] for w, q, _, c in jobs], indent=0, ensure_ascii=False))
