"""Opus 5.5 fast mode at every moment the thinking stream was asked, on one recorded match. Runs where the API key is; stops at a dollar cap.
  python vod_fast.py <video> <cap> > out.json"""
import asyncio, json, sys, time
import odds
from vod_quick_call import WAYS

ARGS = lambda heard, cat, timeout=8: {**(a := odds.args("claude-opus-5-5", WAYS["quick exact"][1], heard, cat, timeout)), "extra_body": {**a["extra_body"], "speed": "fast"}}


async def run(v, cap):
    import answerer  # noqa: F401  (.env)
    import anthropic
    import vod_cuts as C
    cl, gate, spent = anthropic.AsyncAnthropic(max_retries=0), asyncio.Semaphore(8), 0.0
    Q = {str(q["n"]): q for q in json.load(open(C.HERE / f"vods/{v}.json"))["tossups"]}
    P = json.load(open(C.HERE / f"vods/{v}.odds-flux.json"))
    out = {k: [{"t": c["t"], "heard": c["heard"]} for c in p] for k, p in P.items()}

    async def one(k, c):
        nonlocal spent
        async with gate:
            if spent > cap:
                return
            t0 = time.perf_counter()
            try:
                r = odds.read(await cl.messages.create(**ARGS(c["heard"], Q[k.split("|")[0]]["cat"])), c["heard"], 8, 40, t0)
                c.update(a=r["a"], p=r["p"], lat=time.perf_counter() - t0, usd=r["usd"]); spent += r["usd"]
            except Exception as e:
                c["err"] = repr(e)[:200]
    await asyncio.gather(*(one(k, c) for k, p in out.items() for c in p))
    print(json.dumps(out)); print("spent", round(spent, 2), "failed", sum("err" in c for p in out.values() for c in p), "skipped", sum("a" not in c and "err" not in c for p in out.values() for c in p), file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1], float(sys.argv[2])))
