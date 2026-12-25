"""How soon does each spoken word reach us: Deepgram nova-3 (live today) vs Flux. Deepgram credit only (~9 min of audio)."""
import asyncio, json, os, re, sys, time
import answerer  # noqa: F401  (.env)
import websockets
from urllib.parse import quote
import vod_bench as B
import vod_cuts as C

V = "6PeJtR8a22I"
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
URL = "wss://api.deepgram.com/v2/listen?model=flux-general-en&encoding=linear16&sample_rate=16000&eot_threshold=0.9&eot_timeout_ms=10000"


async def flux(pcm, hint=None, start=()):
    """hint(text) -> hint words for the rest, or None; start: hint words from the first sound"""
    out, done, sent, last, busy = [], {}, None, -9, False
    async with websockets.connect(URL + "".join("&keyterm=" + quote(w) for w in start), additional_headers={"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}"}) as ws:
        t0 = time.perf_counter()

        async def up():
            step = 2560
            for i in range(0, len(pcm) + 64000, step):
                await asyncio.sleep(max(0, (i + step) / 32000 - (time.perf_counter() - t0)))
                await ws.send(pcm[i:i + step].ljust(step, b"\0"))
            await ws.send(json.dumps({"type": "CloseStream"}))
        task = asyncio.create_task(up())
        async for m in ws:
            d = json.loads(m)
            if d.get("type") == "TurnInfo":
                done[d["turn_index"]] = d.get("transcript", "")
                out.append([round(time.perf_counter() - t0, 2), " ".join(done[k] for k in sorted(done) if done[k])])
                if hint and not busy and out[-1][1] and time.perf_counter() - last > .5 and (w := hint(out[-1][1])) and w != sent:
                    sent, last, busy = w, time.perf_counter(), True
                    await ws.send(json.dumps({"type": "Configure", "keyterms": w}))
            elif d.get("type") in ("Error", "ConfigureFailure", "ConfigureSuccess"):
                busy = False
                if d["type"] != "ConfigureSuccess":
                    print(d)
        await task
    return out


def arrivals(heard, words):
    """first time each spoken word shows up at about its place in the transcript"""
    lag = []
    for i, (w, end) in enumerate(words):
        for t, txt, *_ in heard:
            tk = [norm(x) for x in txt.split()]
            if w in tk[max(0, i - 4):i + 5]:
                lag.append(t - end)
                break
    return lag


async def main():
    qs = json.load(open(C.HERE / f"vods/{V}.json"))["tossups"]
    ears = json.load(open(C.HERE / f"vods/{V}.ears.results.json"))
    W = json.load(open(B.AUDIO / f"{V}.dg.json"))["results"]["channels"][0]["alternatives"][0]["words"]
    gate, res = asyncio.Semaphore(12), {}

    async def one(q):
        async with gate:
            cut = q["buzzes"][0][0] if q["buzzes"] else q["end"]
            res[q["n"]] = await flux(B.clip(V, q["start"], cut))
    await asyncio.gather(*(one(q) for q in qs))
    (C.HERE / f"vods/{V}.flux.json").write_text(json.dumps(res))
    a, b, lost = [], [], []
    for q in qs:
        cut = (q["buzzes"][0][0] if q["buzzes"] else q["end"]) - q["start"]
        w = [(norm(x["word"]), x["end"] - q["start"]) for x in W if x["start"] >= q["start"] - .05 and x["end"] - q["start"] <= cut]
        x, y = arrivals(ears[str(q["n"])]["first"]["heard"], w), arrivals(res[q["n"]], w)
        a += x; b += y
        if q["n"] in (4, 5, 7, 11, 20, 22, 23, 32, 35):
            print(q["n"], "nova last-word lag", round(x[-1], 2), "flux", round(y[-1], 2), "|", res[q["n"]][-1][1][-90:])
    for n, z in (("nova-3", a), ("flux", b)):
        z.sort(); print(n, len(z), "words, lag median", round(z[len(z) // 2], 2), "90th", round(z[int(.9 * len(z))], 2))
if __name__ == "__main__":
    asyncio.run(main())
