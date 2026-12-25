"""The honest rerun: one question per call at low effort, as the live bot would ask, and every check pays its own measured delay.
  python3 vod_live.py ask <ids>    -> vods/<id>.plan.live.json (adds lat = seconds for the whole call, think = thinking tokens)
Then:  PLAN_TAG=.live python3 vod_plan.py grade <ids>"""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import vod_cuts as C
from vod_plan import PLAN

MODEL = os.environ.get("VOD_MODEL", "claude-opus-5-6")


def one(cat, c):
    if "lat" in c:
        return
    msg = PLAN + json.dumps([{"id": "1", "category": cat, "heard": c["heard"]}], ensure_ascii=False)
    for _ in range(3):
        try:
            r = subprocess.run(["claude", "-p", "--model", MODEL, "--effort", "low", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                                "--output-format", "json"], input=msg, capture_output=True, text=True, timeout=60,
                               env={**os.environ, "MAX_THINKING_TOKENS": "0"})
            d = json.loads(r.stdout)
            g = json.loads(re.search(r"\{.*\}", d["result"], re.S).group())["1"]
            c.update(a=str(g["a"]), p=float(g["p"]) / 100, work=str(g.get("work", "")),
                     next=[{"hear": str(z["hear"]), "a": str(z["a"]), "p": float(z["p"]) / 100} for z in g.get("next") or []],
                     lat=round(d["duration_api_ms"] / 1000, 2), think=d["usage"]["output_tokens_details"]["thinking_tokens"],
                     out=d["usage"]["output_tokens"])
            return
        except Exception as e:
            c["err"] = repr(e)[:120]


if __name__ == "__main__":
    for v in sys.argv[2:]:
        f = C.HERE / f"vods/{v}.plan{os.environ.get('PLAN_TAG', '.live')}.json"
        qs, _ = C.data(v)
        src = json.load(open(f if f.exists() else C.HERE / f"vods/{v}.plan.json"))
        res = {n: [c if "lat" in c else {"t": c["t"], "heard": c["heard"]} for c in r] for n, r in src.items()}
        with ThreadPoolExecutor(int(os.environ.get("JOBS", 14))) as ex:
            list(ex.map(lambda a: one(*a), [(q["cat"], c) for q in qs for c in res[str(q["n"])]]))
        f.write_text(json.dumps(res, indent=1, ensure_ascii=False))
        L = sorted(c["lat"] for r in res.values() for c in r if "lat" in c)
        print(v, "asked", len(L), "of", sum(map(len, res.values())), "| delay median", L[len(L) // 2], "90th", L[int(.9 * len(L))],
              "| thought in", sum(c.get("think", 0) > 0 for r in res.values() for c in r), flush=True)
