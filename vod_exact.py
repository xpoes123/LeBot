"""Multiple choice under the official rule: an answer in words counts only if it is the choice word for word (rule 3-3). Regrades every recorded set, then asks again, with a prompt
that knows the rule, wherever no choice had been read yet.   python3 vod_exact.py regrade|ask     (ask adds c["x"] = {a, p, lat, ok}; vod_early.EXACT switches to it)"""
import json, random, sys
from concurrent.futures import ThreadPoolExecutor
import nsba_field as NF
import vod_quick_call as K, vod_ready as R, vod_terse as T
import vod_cuts as C

CMD = NF.CMD


def load():
    files, jobs = {}, []
    for v in (*NF.E.FOUR, *NF.ROOMS, *T.SETS):
        Q = T.questions(v)
        for way, f in (("think exact", T.src(v)), ("quick exact", T.dst(v))):
            files[f] = json.loads(f.read_text())
            for k, p in files[f].items():
                q = Q[k if v in T.SETS else k.split("|")[0]]
                jobs += [(way, q, c["heard"], c) for c in p if q["mc"] and "a" in c]
    return files, jobs


if __name__ == "__main__":
    files, jobs = load()
    save = lambda: [f.write_text(json.dumps(d, ensure_ascii=False)) for f, d in files.items()]
    if CMD == "regrade":
        before = [bool(c.get("ok")) for *_, c in jobs]
        R.grade_exact([(q, c) for _, q, _, c in jobs]); save()
        print(len(jobs), "multiple choice checks; right before", sum(before), "now", sum(bool(c["ok"]) for *_, c in jobs))
    else:
        todo = [(w, q, h, c.setdefault("x", {})) for w, q, h, c in jobs if C.choice_at(h, 0) is None and "lat" not in c.get("x", {})]
        random.Random(0).shuffle(todo)
        with ThreadPoolExecutor(24) as ex:
            list(ex.map(K.one, todo))
        save()
        R.grade_exact([(q, x) for _, q, _, x in todo]); save()
        print("asked", len(todo), "failed", sum("lat" not in x for *_, x in todo), "right", sum(bool(x.get("ok")) for *_, x in todo))
