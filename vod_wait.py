"""Unsure when the question ends: which way of thinking longer gets it right, and how fast on the real API?
  python3 vod_wait.py list > waits.json      <server venv>/python vod_wait.py run waits.json 3 > out.json      python3 vod_wait.py grade waits.json out.json"""
import asyncio, json, sys, time

WAYS = {"sonnet low": ("sonnet", "low"), "sonnet medium": ("sonnet", "medium"), "opus low": ("opus", "low"), "opus medium": ("opus", "medium"), "opus5.5 low": ("claude-opus-5-5", "low")}
MODEL = {"sonnet": "claude-sonnet-5-6", "opus": "claude-opus-5-6"}


def pick():
    import vod_bench as B, vod_ref as F, vod_terse as T
    out = [{"cat": "MATH", "gold": "2√3289/23, which equals √(572/23), about 4.99", "heard": "Math, short answer. Cyclic quadrilateral ABCD is inscribed in a circle such that AB equals three, BC equals five, CD equals four, and DA equals two. What is the length of diagonal AC?"}]
    for s in ("iso", "ssb", "nsba4"):
        Q = T.questions(s)
        for k, p in json.loads((T.LV / f"{s}.json").read_text()).items():
            p = [x for x in p if "ok" in x]
            if p and p[-1]["p"] < .65:
                out.append({"cat": Q[k]["cat"], "gold": str(Q[k]["gold"]), "heard": p[-1]["heard"], "was": [p[-1]["a"], p[-1]["p"], p[-1]["ok"]]})
    for v in F.NSBA:
        R = json.load(open(f"vods/{v}.odds-sonnet-play1.5.results.json"))
        for q in json.load(open(f"vods/{v}.json"))["tossups"]:
            r = R[str(q["n"])]["first"]; b = r["buzz"]
            if b and q["end"] and b["t"] >= q["end"] - q["start"] - .2 and (b.get("p") or 0) < .65 and not (q["buzzes"] and q["buzzes"][0][0] - q["start"] <= b["t"]):
                out.append({"cat": q["cat"], "gold": q["gold"], "heard": b["heard"], "was": [b["guess"], b.get("p"), bool(r.get("ok"))]})
    json.dump(out, sys.stdout, ensure_ascii=False)


async def run(qs, n):
    import anthropic, odds
    c, gate, out, usd = anthropic.AsyncAnthropic(max_retries=0), asyncio.Semaphore(8), [], 0

    async def one(i, way):
        async with gate:
            m, e = WAYS[way]; m = MODEL.get(m, m); s = time.perf_counter()
            try:
                a = odds.args(m, odds.ASK, qs[i]["heard"], qs[i]["cat"], 12)
                a["max_tokens"] = max(a.get("max_tokens", 0), 3000)
                a.setdefault("extra_body", {}); (a["output_config"] if "output_config" in a else a["extra_body"].setdefault("output_config", {}))["effort"] = e
                r = odds.read(await c.messages.create(**a), qs[i]["heard"], 5, 25, s)
                out.append({"i": i, "way": way, "lat": round(time.perf_counter() - s, 2), "a": r["a"], "p": r["p"], "usd": r.get("usd", 0)})
            except Exception as x:
                out.append({"i": i, "way": way, "error": repr(x)[:200]})
    await asyncio.gather(*(one(i, w) for w in WAYS for i in range(len(qs)) for _ in range(n)))
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        pick()
    elif sys.argv[1] == "run":
        asyncio.run(run(json.load(open(sys.argv[2])), int(sys.argv[3])))
    else:
        import vod_ready as R
        qs, out = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
        ok = [r for r in out if "lat" in r]; print("failed", len(out) - len(ok), next((r["error"] for r in out if "error" in r), ""), "| cost $%.2f" % sum(r["usd"] or 0 for r in ok))
        todo = [({"gold": qs[r["i"]]["gold"], "cat": qs[r["i"]]["cat"], "mc": qs[r["i"]]["gold"][1:2] == ")"}, r) for r in ok]
        for q, r in todo: r["heard"] = qs[r["i"]]["heard"]
        R.grade(todo)
        print(len(qs), "questions; guessed at the time, right:", sum(bool(q.get("was", [0, 0, 0])[2]) for q in qs))
        for w in WAYS:
            z = [r for r in ok if r["way"] == w]
            if z:
                l = sorted(r["lat"] for r in z)
                print(f"{w:14} right {sum(bool(r.get('ok')) for r in z)}/{len(z)} | median {l[len(l) // 2]:.1f} s | right within 2.5 s {sum(bool(r.get('ok')) and r['lat'] <= 2.5 for r in z) / len(z):.0%}, 3.5 s {sum(bool(r.get('ok')) and r['lat'] <= 3.5 for r in z) / len(z):.0%} | diagonal: {[(r['a'][:14], r['lat']) for r in z if r['i'] == 0]}")
