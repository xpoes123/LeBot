"""NSBA season 1 games: casual online reading, Discord audio. Real Flux transcripts, Sonnet by claude -p (real delays), LeBot's exact end-of-question rules
including the false ends (a mid-question "?" or a 1.5 s pause).   ./botvenv/bin/python vod_nsba.py listen <ids>   python3 vod_nsba.py ask|score <ids>"""
import asyncio, json, sys
from concurrent.futures import ThreadPoolExecutor
import odds
import vod_bench as B
import vod_cuts as C
import vod_odds as O
import player as P
import vod_ready as R
from vod_dense import grid

F = lambda v, k: C.HERE / f"vods/{v}.{k}.json"
QS = lambda v: json.load(open(C.HERE / f"vods/{v}.json"))["tossups"]
WIN = 2.2


async def listen(vs):
    import answerer  # noqa: F401  (.env)
    from vod_flux import flux
    gate, res = asyncio.Semaphore(16), {v: {} for v in vs}

    async def one(v, q, name, s, cut):
        async with gate:
            res[v][f"{q['n']}|{name}"] = await flux(B.clip(v, s, cut))
    await asyncio.gather(*(one(v, q, *p) for v in vs for q in QS(v) for p in B.passes(q)))
    for v in vs:
        F(v, "flux").write_text(json.dumps(res[v]))
        print(v, len(res[v]), "clips, empty:", [k for k, h in res[v].items() if not h or not h[-1][1]])


def ask(vs):
    from vod_rough import one
    todo, out = [], {}
    for v in vs:
        H, W = json.load(open(F(v, "flux"))), json.load(open(B.AUDIO / f"{v}.dg.json"))["results"]["channels"][0]["alternatives"][0]["words"]
        f = F(v, "odds-flux")
        out[v] = json.load(open(f)) if f.exists() else {k: [{"t": t, "heard": w} for t, w in grid({"heard": h})] for k, h in H.items()}
        for q in QS(v):
            if q["end"] and f"{q['n']}|clean" not in out[v]:      # whole question, transcribed offline with full context: how much do bad ears cost?
                out[v][f"{q['n']}|clean"] = [{"t": 0, "heard": " ".join(w["punctuated_word"] for w in W if q["start"] <= w["start"] and w["end"] <= q["end"] + .05)}]
            todo += [(q, c) for k, P in out[v].items() if k.split("|")[0] == str(q["n"]) for c in P]
    with ThreadPoolExecutor(22) as ex:
        list(ex.map(lambda a: one(a[0]["cat"], a[1]), todo))
    R.grade(todo)
    for v in vs:
        F(v, "odds-flux").write_text(json.dumps(out[v], indent=1, ensure_ascii=False))
    print("checks", len(todo), "failed", sum("lat" not in c for _, c in todo))


PAUSE_S = 1.5


def end_time(h):
    """when the live runner would call the question over, right or wrong"""
    for i, (t, txt) in enumerate(h):
        if i and txt == h[i - 1][1]:
            continue
        nxt = next((u for u, x in h[i + 1:] if x != txt), 1e9)
        if B.is_mc(txt) and C.choice_at(txt, 3) is not None:
            return t, "choice Z"
        if P.over(txt) and nxt - t >= O.QUIET_S:
            return t + O.QUIET_S, "question mark"
        wait = P.pause(txt, PAUSE_S)
        if O.started(txt) and nxt - t >= wait:
            return t + wait, "pause"
    return 1e9, "never"


def play(h, plan, bar):
    good, (k, why) = [c for c in plan if "ok" in c and "lat" in c], end_time(h)
    t = min([c["t"] + c["lat"] for c in good if c["p"] >= bar], default=1e9)
    if t >= k:
        t = k
    else:
        why = "sure"
    if t > 1e8:
        return None, False, why
    have = [c for c in good if c["t"] + c["lat"] <= t + (WIN if why != "sure" else 0) + 1e-6 and c["t"] <= t + .5]
    return t, bool(have and max(have, key=lambda c: c["t"])["ok"]), why


def score(vs, bar, show=False):
    tot, labs = [0, 0], []
    for v in vs:
        H, P, pts = json.load(open(F(v, "flux"))), json.load(open(F(v, "odds-flux"))), [0, 0]
        for q in QS(v):
            res = {}
            for name, *_ in B.passes(q):
                t, ok, why = play(H[f"{q['n']}|{name}"], P[f"{q['n']}|{name}"], bar)
                res[name] = {"buzz": {"t": t} if t is not None else None, "ok": ok, "why": why}
            b, r, lab = B.outcome(q, res)
            pts[0] += b; pts[1] += r; labs.append(lab)
            if show:
                f = res["first"]
                h1 = q["buzzes"][0] if q["buzzes"] else None
                print(f"{q['n']:2} {q['cat'][:6]:6} {'MC' if q['mc'] else 'SA'} bot {f['buzz']['t'] if f['buzz'] else 0:5.1f}s {f['why']:13} {'ok' if f['ok'] else 'X '} | human {h1[0] - q['start'] if h1 else 0:5.1f}s {'ok' if h1 and h1[2] else 'X '} | {lab:22} {b:2}-{r} | {q['gold'][:34]:34} | {H[str(q['n']) + '|first'][-1][1][-110:]}")
        print(f"   {v} at {bar:.0%}: LeBot {pts[0]} - both teams {pts[1]}")
        tot = [tot[0] + pts[0], tot[1] + pts[1]]
    won = sum(O.won(x) for x in labs)
    print(f"bar {bar:.0%}: {tot[0]}-{tot[1]}, won {won} of {len(labs)}, wrong interrupts {labs.count('bot wrong interrupt')}")


if __name__ == "__main__":
    cmd, vs = sys.argv[1], sys.argv[2:]
    if cmd == "listen":
        asyncio.run(listen(vs))
    elif cmd == "ask":
        ask(vs)
    else:
        score(vs, odds.BRAINS["sonnet"][1], True)
        for b in (.98, .95, .9, .85, .8):
            score(vs, b)
        z = [(P[f"{q['n']}|clean"][0].get("ok"), bool(P[f"{q['n']}|first"] and P[f"{q['n']}|first"][-1].get("ok"))) for v in vs for P in [json.load(open(F(v, "odds-flux")))] for q in QS(v) if q["end"]]
        print(f"{len(z)} questions read in full: Sonnet right on the clean transcript {sum(a for a, _ in z)}, on what Flux heard live (up to the human's buzz) {sum(b for _, b in z)}")
