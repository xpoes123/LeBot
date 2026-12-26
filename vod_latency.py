"""Real API delay and accuracy of the possible streams, side by side on the same recorded transcripts. Runs where the API key is (the test copy); spends credit, capped.
  python vod_latency.py run [n] > out.json       python3 vod_latency.py grade out.json"""
import asyncio, json, random, statistics as st, sys, time
import odds
import vod_cuts as C
from vod_quick_call import TERSE, WAYS as W

SETS = ("7V2sxvkgr4Y", "L54LJ48LI54", "PG1B47M-ZJ0", "8tAr9lY8zuk", "6PeJtR8a22I")
LOW = {"output_config": {"effort": "low"}}
S, H = "claude-sonnet-5-6", "claude-haiku-5-5"
WAYS = {"sonnet think": (S, odds.ASK, LOW), "sonnet quick": (S, W["quick exact"][1], LOW),
        "haiku quick, no thinking": (H, W["quick exact"][1], {"thinking": {"type": "disabled"}}), "haiku quick, low": (H, W["quick exact"][1], LOW)}
OFF, Q = {"thinking": {"type": "disabled"}}, W["quick exact"][1]
MORE = {"sonnet 5.5, no up-front thinking": ("claude-sonnet-5-5", Q, {"thinking": {"type": "between_tools"}, **LOW}), "sonnet 5, no thinking": ("claude-sonnet-5", Q, {**OFF, **LOW}),
        "opus 5, no thinking": ("claude-opus-5", Q, {**OFF, **LOW}), "opus 4.8, no thinking": ("claude-opus-4-8", Q, {**OFF, **LOW})}
SLOW = {"sonnet 5.6 think": (S, odds.ASK, LOW), "opus 5, no thinking, may write work": ("claude-opus-5", odds.ASK, {**OFF, **LOW}), "opus 5.6 think": ("claude-opus-5-6", odds.ASK, LOW), "opus 5.5 think": ("claude-opus-5-5", odds.ASK, LOW)}
O55 = "claude-opus-5-5"
FAST = {"sonnet 5.6 think": (S, odds.ASK, LOW), "opus 5, no thinking": ("claude-opus-5", Q, {**OFF, **LOW}), "opus 5.5 think": (O55, odds.ASK, LOW),
        "opus 5.5 fast": (O55, odds.ASK, {**LOW, "speed": "fast"}), "opus 5.5 fast, short prompt": (O55, Q, {**LOW, "speed": "fast"})}
if "fast" in sys.argv:
    WAYS = FAST
if "slow" in sys.argv:
    WAYS = SLOW
if "more" in sys.argv:
    WAYS = MORE


def sample(n):
    out = []
    for v in SETS:
        Q = {str(q["n"]): q for q in json.load(open(C.HERE / f"vods/{v}.json"))["tossups"]}
        for k, p in json.load(open(C.HERE / f"vods/{v}.odds-terse.json")).items():
            q = Q[k.split("|")[0]]
            out += [{"v": v, "k": k, "cat": q["cat"], "mc": q["mc"], "gold": q["gold"], "heard": c["heard"]} for c in p[len(p) // 2:]]
    return random.Random(5).sample(out, n)


async def run(n):
    import answerer  # noqa: F401  (.env)
    import anthropic
    cl, gate, rows = anthropic.AsyncAnthropic(max_retries=0), asyncio.Semaphore(6), sample(n)
    await asyncio.gather(*(cl.models.retrieve(S) for _ in range(6)))

    async def one(r, w):
        model, prompt, extra = WAYS[w]
        async with gate:
            t0 = time.perf_counter()
            try:
                async with cl.messages.stream(model=model, max_tokens=2000, system=prompt, extra_body=extra, timeout=20,
                                              messages=[{"role": "user", "content": json.dumps({"category": r["cat"], "heard": r["heard"]})}]) as s:
                    first = None
                    async for _ in s.text_stream:
                        first = first or time.perf_counter() - t0
                    m = await s.get_final_message()
                d = odds.read(m, r["heard"], 0, 0, t0)
                r[w] = {"a": d["a"], "p": d["p"], "lat": time.perf_counter() - t0, "first": first, "in": m.usage.input_tokens, "out": m.usage.output_tokens}
            except Exception as e:
                r[w] = {"err": repr(e)[:200]}
    jobs = [(r, w) for r in rows for w in WAYS]
    random.Random(6).shuffle(jobs)
    await asyncio.gather(*(one(*j) for j in jobs))
    print(json.dumps(rows))


def grade(f):
    from vod_ready import grade as g
    R = json.load(open(f))
    g([(r, r[w]) for r in R for w in WAYS if w in r])
    for w in WAYS:
        x = [r[w] for r in R if "a" in r.get(w, {})]
        if not x:
            print(w, "all failed", R[0].get(w)); continue
        l = sorted(c["lat"] for c in x); sure = [c["ok"] for c in x if c["p"] >= .92]
        print(f"{w:26} n {len(x)} median {st.median(l):.2f} s, 90th {l[int(.9 * len(l))]:.2f}, first text {st.median(c['first'] for c in x if c['first']):.2f}, inside 1.5 s {sum(t < 1.5 for t in l) / len(l):.0%} | right {sum(c['ok'] for c in x) / len(x):.0%}"
              f" | 92%+ sure {sum(sure)}/{len(sure)} | tokens in {st.mean(c['in'] for c in x):.0f} out {st.mean(c['out'] for c in x):.0f}")


if __name__ == "__main__":
    asyncio.run(run(int(sys.argv[2]) if len(sys.argv) > 2 else 60)) if sys.argv[1] == "run" else grade(sys.argv[2])
