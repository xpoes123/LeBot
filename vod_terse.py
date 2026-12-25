"""Answer-only Sonnet at every recorded check -> a second, faster stream next to the thinking one.  python3 vod_terse.py <match id | iso | ssb> ...   (claude -p)
Saved as {key: [{t, heard, a, p, lat, ok}]} in vods/<id>.odds-terse.json or ~/data/lebot/levels/<set>-terse.json. Resumable."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import vod_nsba as N, vod_ready as R
import vod_quick_call as K

SETS = ("iso", "ssb", "nsba4")
LV = Path.home() / "data/lebot/levels"
src = lambda v: LV / f"{v}.json" if v in SETS else N.F(v, "odds-flux")
dst = lambda v: LV / f"{v}-terse.json" if v in SETS else N.F(v, "odds-terse")


def questions(v):
    if v == "iso":
        import iso_levels as I
        return {str(k): q for k, q in I.load()[0].items()}
    if v == "nsba4":
        import nsba4
        return nsba4.questions()
    if v == "ssb":
        import vod_levels as L
        return {"|".join(k): q for k, q in L.load()[0].items()}
    return {str(q["n"]): q for q in N.QS(v)}


if __name__ == "__main__":
    todo, out = [], {}
    for v in sys.argv[1:]:
        Q, P = questions(v), json.loads(src(v).read_text())
        out[v] = json.loads(dst(v).read_text()) if dst(v).exists() else {k: [{"t": c["t"], "heard": c["heard"]} for c in p] for k, p in P.items() if not k.endswith("|clean")}
        todo += [(Q[k if v in SETS else k.split("|")[0]], c) for k, p in out[v].items() for c in p]
    with ThreadPoolExecutor(24) as ex:
        list(ex.map(lambda a: K.one(("sonnet terse", a[0], a[1]["heard"], a[1])) if "lat" not in a[1] else None, todo))
    save = lambda: [dst(v).write_text(json.dumps(o, ensure_ascii=False)) for v, o in out.items()]
    save()
    for i in range(0, len(todo), 1500):
        R.grade(todo[i:i + 1500]); save()
    print(sys.argv[1:], "checks", len(todo), "failed", sum("lat" not in c for _, c in todo), "ungraded", sum("ok" not in c for _, c in todo))
