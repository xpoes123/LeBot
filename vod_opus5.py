"""Opus 5 with thinking off as the quick stream, at every recorded quick check: c["o"] = {a, p, ok}. Answers by claude -p; delays in the simulations come from the real API (vod_latency.py).
  python3 vod_opus5.py         resumable"""
import json, random, sys, threading
from concurrent.futures import ThreadPoolExecutor
sys.argv = ["x", "one", "1.5", ".5"]
import nsba_field as NF
import vod_lists as VL
import vod_quick_call as K, vod_ready as R, vod_terse as T


def load():
    files, jobs = {}, []
    for v in (*NF.E.FOUR, *NF.ROOMS, *T.SETS):
        Q, f = T.questions(v), T.dst(v)
        files[f] = json.loads(f.read_text())
        jobs += [(Q[k if v in T.SETS else k.split("|")[0]], c) for k, p in files[f].items() for c in p if "lat" in c]
    for s in ("one", "nsba4", "dev"):
        f = T.LV / f"lists-{s}.json"
        files[f] = json.loads(f.read_text())
        D = VL.dev()[0] if s == "dev" else T.questions("nsba4") if s == "nsba4" else {}
        jobs += [(D[k] if D else T.questions(k.split("|")[0])[k.split("|")[1]], c) for k, p in files[f].items() for c in p["quick"] if "lat" in c]
    return files, jobs


if __name__ == "__main__":
    files, jobs = load()
    lock = threading.Lock()

    def save():
        with lock:
            for f, d in files.items():
                f.write_text(json.dumps(d, ensure_ascii=False))
    todo = [(q, c) for q, c in jobs if "lat" not in c.get("o", {})]
    random.Random(0).shuffle(todo)
    for i in range(0, len(todo), 2400):
        part = todo[i:i + 2400]
        with ThreadPoolExecutor(24) as ex:
            list(ex.map(lambda a: K.one(("opus5", a[0], a[1]["heard"], a[1].setdefault("o", {}))), part))
        save(); print(i + len(part), "of", len(todo), flush=True)
    R.grade([(q, c["o"]) for q, c in jobs if "a" in c.get("o", {})]); save()
    print("failed", sum("lat" not in c["o"] for _, c in jobs), "right", sum(bool(c["o"].get("ok")) for _, c in jobs), "of", len(jobs), "| sonnet quick right", sum(bool(c.get("ok")) for _, c in jobs))
