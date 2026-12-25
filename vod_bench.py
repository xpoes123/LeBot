"""LeBot vs. the humans in a real match video: replay each tossup's AUDIO, in real time, through the live server
(/listen Deepgram relay -> /analyze every word) with read.html's buzz logic, and race the players' actual buzzers.

The clip stops at the human's buzz (their answer is never heard); silence follows, so the log also shows what the bot
would have said having heard the same words. If the bot buzzes first, the reader stops READER_STOP_S later.
After a wrong human buzz the bot races the rebound (the full re-reading if it was an interrupt).

  run:      ./botvenv/bin/python vod_bench.py v0H_vISF2mA [--only 3,7] [--mode balanced] [--tag x]   (spends API credit)
            against the deployed server; BENCH_URL=http://127.0.0.1:PORT for a local one
  report:   ./botvenv/bin/python vod_bench.py v0H_vISF2mA --report      (free; needs "ok" graded in the results file)
  check:    ./botvenv/bin/python vod_bench.py --check
Labels: vods/<id>.json. Audio: ~/data/lebot/vods/<id>.wav (16 kHz mono). Results: vods/<id>.<tag>.results.json
"""
import argparse
import asyncio
import json
import os
import re
import time
import wave
from pathlib import Path

HERE = Path(__file__).parent
AUDIO = Path.home() / "data/lebot/vods"
BASE = os.environ.get("BENCH_URL", "https://lebot.djiang.xyz")   # the deployed server
RATE = 16000
READER_STOP_S = 0.5    # a moderator finishes the word after a buzz
TAIL_S = 9.0           # silence after the clip: time for the end-of-question buzz + answer
WINDOW_S = 2.6         # read.html's answer window (2 s + recognition slack)

CATS = [(r"\bbio", "BIOLOGY"), (r"\bchem", "CHEMISTRY"), (r"\bphysics", "PHYSICS"), (r"\bmath", "MATH"),
        (r"\bearth|\bspace\b", "EARTH_SPACE"), (r"\benergy", "ENERGY")]


def is_mc(t):
    return bool(re.search(r"multiple[- ]?choice", t[:150], re.I) or re.match(r"(?:\W*(?!short|multiple)\w+){1,5}\W+multiple\b", t, re.I)
                or re.search(r"which (?:of )?(?:the|these) (?:following|falling|flying)\b", t, re.I) and not re.search(r"short[- ]answer", t[:150], re.I) or re.search(r"(?:^|[\s.,;:?])w[,.:)]\s", t, re.I))


def mc_past_y(t):
    if not is_mc(t):
        return False
    at = 0
    for i, pat in enumerate((r"(?:^|[\s.,;:?])w[,.:)]?\s+[a-z0-9]", r"(?:^|[\s.,;:])x[,.:)]?\s+[a-z0-9]",
                r"(?:^|[\s.,;:])(?:y|why)[,.:)]?\s+[a-z0-9]")):
        m = re.compile(pat, re.I).search(t[at:])
        if not m:
            return False
        at += m.end()
    return True


def ends_question(t):
    return bool(re.search(r"\?\s*$", t)) and not is_mc(t)


def named(d):
    return bool(d and d.get("guess") and d["guess"] != "…" and d["guess"].upper() != "UNKNOWN")


class Replay:
    """One question; the state and rules mirror read.html. All times are seconds since the clip's first sample."""

    LISTEN = ""      # extra /listen parameters
    SOCKET = "listen"

    def __init__(self, http, pcm, category, mode, observe=False, ears=False):
        self.ears = ears             # transcript timing only: no model calls at all
        self.observe = observe       # listen only: log what every word would trigger, answer at the end (vod_policy.py)
        self.http, self.pcm, self.cat, self.mode = http, pcm, category, mode
        self.finals = self.interim = ""
        self.checked = self.inflight = 0
        self.latest = -1
        self.history, self.ticks, self.answers, self.chunks, self.heard = [], [], [], [], []
        self.buzz = None                      # {t, word, kind, guess}
        self.last_words = self.endpoint = self.word_end = 0.0
        self.done, self.tasks = asyncio.Event(), set()

    def now(self):
        return time.perf_counter() - self.t0

    def text(self):
        return (self.finals + " " + self.interim).strip()

    def words(self):
        return self.text().split()

    def spawn(self, co):
        t = asyncio.create_task(co)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)

    async def analyze(self, prefix, fast=True, mode=None, final=False):
        r = await self.http.post(f"{BASE}/analyze", json={
            "prefix": prefix, "category": self.cat, "fast": fast, "mode": mode or self.mode, "final": final,
            "total_words": max(40, len(prefix.split()) * 2), "history": self.history[:] if fast else []})
        r.raise_for_status()
        return r.json()

    def say(self, guess, how):
        """An answer became available: it counts if it is inside the window, or is the first one (late)."""
        t = self.now()
        self.answers.append({"t": round(t, 2), "guess": guess, "how": how})
        if t <= self.buzz["t"] + WINDOW_S or self.buzz["guess"] in ("…", "UNKNOWN"):
            self.buzz["guess"], self.buzz["answered"] = guess, round(t, 2)

    async def answer_both(self, final):
        live = self.text()

        async def direct():
            d = await self.analyze(live, final=final)
            if named(d) and not self.fixed:
                self.say(d["guess"], "live text")

        async def relisten():
            r = await self.http.post(f"{BASE}/relisten", content=b"".join(self.chunks),
                                     headers={"content-type": "audio/webm"})
            txt = r.json().get("text", "")
            if not txt or txt == live or len(txt.split()) < 0.6 * len(live.split()):
                return
            d = await self.analyze(txt, final=final)
            if named(d):
                self.fixed = True
                self.say(d["guess"], "re-listened")
        self.fixed = False
        await asyncio.gather(direct(), relisten(), return_exceptions=True)

    def do_buzz(self, guess, kind):
        self.buzz = {"t": round(self.now(), 2), "word": len(self.words()), "kind": kind, "guess": guess,
                     "heard": self.text()}
        if guess not in ("…", "UNKNOWN"):
            self.buzz["answered"] = self.buzz["t"]
        self.spawn(self.close())

    async def close(self):
        await asyncio.sleep(1.0)
        n = self.buzz["word"]
        if self.ears:
            return self.done.set()
        if self.buzz["kind"] != "end" and len(self.words()) > n:      # overread re-answer
            try:
                d = await self.analyze(self.text(), final=True)
                if named(d) and self.now() - self.buzz["t"] <= 2.0:
                    self.say(d["guess"], "overread")
            except Exception:
                pass
        await asyncio.sleep(max(0, self.buzz["t"] + 4.5 - self.now()))   # keep late answers visible in the log
        self.done.set()

    async def end_question(self):
        if self.buzz:
            return
        text = self.text()
        self.do_buzz("UNKNOWN", "end")
        if self.ears:
            return

        async def full():
            d = await self.analyze(text, fast=False)
            if named(d) and self.now() - self.buzz["t"] <= 2.0:
                self.say(d["guess"], "full solve")

        async def quick():
            d = await self.analyze(text, mode="full", final=True)
            if named(d):
                self.say(d["guess"], "quick")
            await self.answer_both(True)
        await asyncio.gather(full(), quick(), return_exceptions=True)

    async def tick(self, n):
        if self.ears:
            return
        self.inflight += 1
        t = self.now()
        try:
            d = await self.analyze(" ".join(self.words()[:n]))
            self.history.append({"guess": d["guess"] or "UNKNOWN", "mode": "recall", "agrees": bool(d["agrees"]), "words": n})
            self.history.sort(key=lambda h: h["words"])
            self.ticks.append({"t": round(self.now(), 2), "ms": round((self.now() - t) * 1000), "n": n,
                               "guess": d["guess"], "p": d.get("p_gate"), "T": d.get("gate_T"), "mode": d["mode"],
                               "stale": d.get("stale", False), "fire": d["gate_buzz"], "calc": d.get("p_calc")})
            if n < self.latest:
                return
            self.latest = n
            if d["gate_buzz"] and not self.buzz and n >= 3 and not self.observe:
                self.do_buzz(d["guess"], d["mode"])
                if d["mode"] == "calc-ready":
                    self.spawn(self.answer_both(True))
        except Exception as e:
            self.ticks.append({"t": round(self.now(), 2), "n": n, "error": repr(e)[:200]})
        finally:
            self.inflight -= 1

    async def silence(self):
        while not self.buzz and not self.done.is_set():      # 1.5 s after the last words, once the endpoint fired
            await asyncio.sleep(0.05)
            if (self.last_words and self.now() - self.last_words >= 1.5 and self.endpoint >= self.last_words
                    and len(self.words()) >= 5):
                await self.end_question()

    def on_message(self, d):
        if d.get("type") == "Error" or d.get("err_msg"):
            raise RuntimeError(f"transcriber: {d}")
        if d.get("type") != "Results":
            return
        tr = d["channel"]["alternatives"][0]["transcript"] or ""
        if d["is_final"]:
            self.finals += (" " + tr) if tr else ""
            self.interim = ""
        else:
            self.interim = tr
        ws = d["channel"]["alternatives"][0].get("words") or []
        self.heard.append([round(self.now(), 2), self.text(), bool(d.get("speech_final")), bool(d["is_final"]),
                           round(d["start"] + d["duration"], 2), ws[-1]["end"] if ws else None])
        head = " ".join(self.words()[:6])
        self.cat = next((c for p, c in CATS if re.search(p, head, re.I)), self.cat)
        n = len(self.words())
        if tr:
            self.last_words = self.now()
        if d.get("speech_final"):
            self.endpoint = self.now()
        ws = d["channel"]["alternatives"][0].get("words") or []
        if ws:
            self.word_end = ws[-1]["end"]
        quiet = d["start"] + d["duration"] - self.word_end if self.word_end else 0
        if not self.buzz:
            self.decide(d, tr, n, quiet)

    def decide(self, d, tr, n, quiet):
        if n >= 6 and quiet >= (1.0 if ends_question(self.text()) else 1.8):
            self.spawn(self.end_question())
        elif n >= 6 and d.get("speech_final") and ends_question(self.text()):
            self.spawn(self.end_question())
        elif tr and mc_past_y(self.text()) and not self.observe:
            self.do_buzz("…", "mc-past-y")
            self.spawn(self.answer_both(False))
        elif tr and n >= 3 and n > self.checked and self.inflight < 3:
            self.checked = n
            self.spawn(self.tick(n))

    async def run(self):
        import websockets
        key = os.environ.get("LEBOT_KEY", "")
        ff = await asyncio.create_subprocess_exec(   # the browser's MediaRecorder: webm/opus in 100 ms clusters
            "ffmpeg", "-v", "error", "-probesize", "32", "-analyzeduration", "0", "-f", "s16le", "-ar", str(RATE), "-ac", "1",
            "-i", "pipe:0", "-c:a", "libopus", "-b:a", "48k", "-flush_packets", "1", "-cluster_time_limit", "100",
            "-f", "webm", "pipe:1", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        async with websockets.connect(f"ws{BASE[4:]}/{self.SOCKET}?key={key}{self.LISTEN}", max_size=None) as ws:
            self.t0 = time.perf_counter()

            async def feed():
                step = RATE // 10 * 2          # 100 ms of s16
                for i in range(0, len(self.pcm) + int(TAIL_S * RATE) * 2, step):
                    await asyncio.sleep(max(0, (i + step) / 2 / RATE - self.now()))   # a sample exists once it's spoken
                    chunk = self.pcm[i:i + step]
                    if self.buzz and self.now() > self.buzz["t"] + READER_STOP_S:
                        chunk = b""
                    ff.stdin.write(chunk.ljust(step, b"\0"))
                    await ff.stdin.drain()

            async def up():
                while b := await ff.stdout.read(65536):
                    self.chunks.append(b)
                    await ws.send(b)

            async def down():
                async for m in ws:
                    self.on_message(json.loads(m))
            bg = [asyncio.create_task(c) for c in (feed(), up(), down(), self.silence())]
            limit = asyncio.create_task(self.done.wait())
            deadline = len(self.pcm) / 2 / RATE + TAIL_S + 5
            while not limit.done() and self.now() < deadline:
                await asyncio.wait([limit], timeout=0.5)
                for t in bg:
                    if not limit.done() and t.done() and t.exception():      # /play hangs up once it has answered
                        raise t.exception()
            for t in [*bg, limit, *self.tasks]:
                t.cancel()
            await asyncio.gather(*bg, limit, *self.tasks, return_exceptions=True)
        if ff.returncode is None:
            ff.kill()
            await ff.wait()
        return {"buzz": self.buzz, "answers": self.answers, "ticks": self.ticks, "heard": self.heard, "cat": self.cat}


def clip(vid, a, b):
    with wave.open(str(AUDIO / f"{vid}.wav")) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
        w.setpos(int(a * RATE))
        return w.readframes(int((b - a) * RATE))


def passes(q):
    """The bot's chances on a tossup: (name, clip start, clip cut). The cut is the human buzz, else the question end."""
    first = q["buzzes"][0][0] if q["buzzes"] else None
    out = [("first", q["start"], first or q["end"])]
    if q.get("reread"):
        r = q["reread"]
        out.append(("reread", r["start"], r["buzz"][0] if r.get("buzz") else r["end"]))
    return out


def outcome(q, res):
    """-> (points for the bot, points for the room, label). +4 correct, -4 (to the other side) for a wrong interrupt."""
    b = res["first"]["buzz"]
    room = [(t, ok) for t, _team, ok in q["buzzes"]]
    t_bot = q["start"] + b["t"] if b else float("inf")
    ok = bool(b and res["first"].get("ok"))
    if q["buzzes"] and t_bot >= room[0][0]:            # a human was first
        if room[0][1]:
            return 0, 4, "human first"
        if q.get("reread"):                            # wrong interrupt: the bot hears the whole question again
            r, h = res["reread"], q["reread"].get("buzz")
            rb = r["buzz"]
            t2 = q["reread"]["start"] + rb["t"] if rb else float("inf")
            pen = 4 if q["end"] is None else 0
            if h and t2 >= h[0] and h[2]:
                return pen, 4, "human first (rebound)"
            if r.get("ok"):
                return pen + 4, 0, "bot (rebound)"
            return pen, 4 if h and h[2] else 0, "bot wrong on rebound"
        if len(room) > 1 and room[1][1] and t_bot >= room[1][0]:
            return 0, 4, "human first (rebound)"
        return (4, 0, "bot (rebound)") if ok else (0, 4 if len(room) > 1 and room[1][1] else 0, "bot wrong on rebound")
    if ok:
        return 4, 0, "bot first" if q["buzzes"] else "bot only"
    interrupt = b and (q["end"] is None or t_bot < q["end"])
    human_gets = any(r[1] for r in room) or bool(q.get("reread") and q["reread"]["buzz"][2])
    return 0, (4 if interrupt else 0) + (4 if human_gets else 0), "bot wrong" + (" interrupt" if interrupt else "")


def report(vid, tag):
    lab = json.load(open(HERE / f"vods/{vid}.json"))
    res = json.load(open(HERE / f"vods/{vid}.{tag}.results.json"))
    bot = room = 0
    print(f"{lab['title']}\n{'#':>2} {'cat':<11} {'fmt':<3} {'bot':>7} {'human':>7}  result")
    for q in lab["tossups"]:
        r = res.get(str(q["n"]))
        if not r:
            continue
        x, y, how = outcome(q, r)
        bot, room = bot + x, room + y
        b, end = r["first"]["buzz"], q["end"]
        ref = end or q["buzzes"][0][0]        # seconds relative to the end of the reading (or the human interrupt)
        bt = f"{q['start'] + b['t'] - ref:+.1f}s" if b else "-"
        ht = f"{q['buzzes'][0][0] - ref:+.1f}s" if q["buzzes"] else "-"
        print(f"{q['n']:>2} {q['cat']:<11} {'MC' if q['mc'] else 'SA':<3} {bt:>7} {ht:>7}  {how:<24} "
              f"{(b or {}).get('guess')!r} {'ok' if r['first'].get('ok') else 'X'} | gold {q['gold']}")
    print(f"tossup points: bot {bot}, humans in the room {room}")


def check():
    assert not mc_past_y("Physics, multiple choice question. Which? W, iron x, tin")
    assert mc_past_y("Physics, multiple choice question. Which? W, iron x, tin y, lead")
    assert ends_question("Short answer. What is it?") and not ends_question("multiple choice. What is it?")
    q = {"start": 0, "end": 10.0, "buzzes": [[11.0, "A", True]]}
    r = lambda t, ok: {"first": {"buzz": {"t": t}, "ok": ok}}
    assert outcome(q, r(9, True))[:2] == (4, 0) and outcome(q, r(12, True))[:2] == (0, 4)
    assert outcome(q, r(9, False))[:2] == (0, 8) and outcome(q, r(10.5, False))[:2] == (0, 4)
    q = {"start": 0, "end": 10.0, "buzzes": [[11.0, "A", False], [15.0, "B", True]]}
    assert outcome(q, r(12, True))[:2] == (4, 0) and outcome(q, r(16, True))[:2] == (0, 4)
    print("ok")


async def main(a):
    import httpx
    import answerer  # noqa: F401  (loads .env for LEBOT_KEY)
    lab = json.load(open(HERE / f"vods/{a.vid}.json"))
    out = HERE / f"vods/{a.vid}.{a.tag}.results.json"
    res = json.load(open(out)) if out.exists() else {}
    only = {int(x) for x in a.only.split(",")} if a.only else None
    async with httpx.AsyncClient(timeout=30, headers={"x-lebot-key": os.environ.get("LEBOT_KEY", "")}) as http:
        gate = asyncio.Semaphore(a.jobs)

        async def one(q):
            async with gate:
                rec = {}
                for name, s, cut in passes(q):
                    r = rec[name] = await Replay(http, clip(a.vid, s, cut), q["cat"], a.mode, a.observe or a.ears, a.ears).run()
                    b, ms = r["buzz"] or {}, sorted(t["ms"] for t in r["ticks"] if "ms" in t)
                    errs = sum("error" in t for t in r["ticks"])
                    print(f"Q{q['n']} {name}: cut {cut - s:.1f}s, bot {b.get('t')}s ({b.get('kind')}) {b.get('guess')!r} "
                          f"answered {b.get('answered')} | gold {q['gold']} | tick {ms[len(ms) // 2] if ms else '-'} ms"
                          + (f" | {errs} TICK ERRORS" if errs else ""), flush=True)
                res[str(q["n"])] = rec
                out.write_text(json.dumps(dict(sorted(res.items(), key=lambda kv: int(kv[0]))), indent=1, ensure_ascii=False))
        await asyncio.gather(*(one(q) for q in lab["tossups"] if not only or q["n"] in only))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("vid", nargs="?")
    p.add_argument("--only")
    p.add_argument("--mode", default="balanced")
    p.add_argument("--tag", default="balanced")
    p.add_argument("--observe", action="store_true", help="never buzz early; log every word for vod_policy.py")
    p.add_argument("--ears", action="store_true", help="transcript timing only (Deepgram credit, no model calls)")
    p.add_argument("--jobs", type=int, default=3, help="questions at once; watch the tick latency if you raise it")
    p.add_argument("--report", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    check() if a.check else report(a.vid, a.tag) if a.report else asyncio.run(main(a))
