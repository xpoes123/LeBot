"""LeBot interactive demo server.
POST /analyze  {prefix, category, total_words, history:[{guess,mode}]}
            -> {guess, mode, stability_run, churn, frac, p_buzz, buzzes, reasoning}
GET  /       -> lebot.html
"""
import asyncio
import hmac
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression

import answerer
import jev
import odds
import upload
from buzzer import load_rows, CATS

app = FastAPI()

PAID = ("/analyze", "/analyze-full", "/analyze-stream", "/relisten")   # endpoints that spend API credit


def _key_ok(given: str) -> bool:
    """LEBOT_KEY (VPS .env) gates the paid endpoints; unset = open (local dev)."""
    want = os.environ.get("LEBOT_KEY", "")
    return not want or hmac.compare_digest(given or "", want)


@app.middleware("http")
async def _require_key(request: Request, call_next):
    if request.url.path in PAID and not _key_ok(request.headers.get("x-lebot-key", "")):
        return JSONResponse({"error": "missing or wrong key: open the page once with ?key=..."}, status_code=401)
    return await call_next(request)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Train on all data at startup (demo — no held-out split)
_X, _y, *_ = load_rows()
_clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(_X, _y)
# + Jev's P(correct) as a feature (jev_ab.py: ev/q +0.3, buzzes earlier); _clf is the fallback when Jev is down
_Xj, _yj, *_ = load_rows(json.load(open(jev.PROBS)))
_clf_jev = LogisticRegression(max_iter=2000, class_weight="balanced").fit(_Xj, _yj)


def _p_buzz(feats, prefix, category, traj):
    """Calibrated P(buzz now is correct): LR+Jev when Jev answers, else the plain LR."""
    pj = jev.p_correct(prefix, category, traj)
    if pj is None:
        return float(_clf.predict_proba(feats)[0, 1]), None
    return float(_clf_jev.predict_proba(np.append(feats, [[pj]], axis=1))[0, 1]), pj

BUZZ_T = 0.75  # raised from 0.70 — old threshold was tuned on Haiku-primary data
_EX = ThreadPoolExecutor(max_workers=16)   # fast-path guesses that a stale-guess buzz may return ahead of


_EX_CUE = ThreadPoolExecutor(max_workers=4)   # silent solves at a unit cue; apart so they never queue behind guesses


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


_OPT_RE = re.compile(r"\b([WXYZ])[\s,.:)]+(.+?)(?=\s+[WXYZ][\s,.:)]|$)", re.I | re.S)


def _mc_letter(value, prefix):
    """Math multiple-choice: the calculator returns a bare value ('28'), but the answer
    should be the option LETTER. If the stem carries four lettered options and value's
    number(s) match one, return 'LETTER (value)'; otherwise return value unchanged."""
    # only remap a BARE numeric answer ('28', '47/48') — never one that already carries a
    # letter, units, or a direction ('X, 2 amperes in'), which is already option-shaped.
    if not value or not re.fullmatch(r"[\d/.,\-\s]+", value.strip()):
        return value
    opts = {}
    for L, t in _OPT_RE.findall(prefix):
        opts[L.upper()] = t.strip()  # last wins: options are at the end, past any stem variables
    vnums = re.findall(r"-?\d+\.?\d*", value)
    if len(opts) < 4 or not vnums:
        return value
    for L in "WXYZ":
        onums = re.findall(r"-?\d+\.?\d*", opts.get(L, ""))
        if onums and set(vnums) <= set(onums):
            return f"{L} ({value})"
    return value


class _Step(BaseModel):
    guess: str
    mode: str
    agrees: bool = False   # live fast path: did Haiku confirm this tick's guess
    words: int = 0         # words heard at this tick (0 = unknown)


class AnalyzeReq(BaseModel):
    prefix: str
    category: str = "BIOLOGY"
    total_words: int = 50
    history: list[_Step] = []
    fast: bool = False   # live bot: Haiku-only anticipation (~0.4s vs ~2-7s)
    mode: str = "balanced"   # live buzz mode, see MODES
    brain: str = ""          # "sonnet" or "opus": the own-odds buzzer (odds.py) instead of Jev + the running guess
    bonus: bool = False      # with brain: a full bonus question, just answer it
    final: bool = False      # the answer the bot will SAY (after a buzz / at the end): computes if it's a calc question


_nsba4 = json.loads(Path("nsba4_questions.json").read_text())


@app.on_event("startup")
def _warm():
    """First live check after a restart took 8 s (client + TLS setup); pay that before anyone reads."""
    import threading
    threading.Thread(target=lambda: answerer.anticipate_fast_confirm(
        "This organelle is the powerhouse of the cell", "BIOLOGY", n=1, haiku=False), daemon=True).start()


@app.get("/")
def index():
    return HTMLResponse(Path("lebot.html").read_text())


@app.get("/watch")
def watch():
    return HTMLResponse(Path("watch.html").read_text())


@app.get("/duel")
def duel():
    return HTMLResponse(Path("duel.html").read_text())


@app.get("/read")
def read_page():
    return HTMLResponse(Path("read.html").read_text())


LISTEN_MAX_S = 180   # one /read question; caps Deepgram spend on this public endpoint
# nova-3: TTS-read tossups, word lag median 0.60 s / p90 1.4 s vs nova-2 0.94 / 2.8 s, WER 14% vs 16%
_DG = ("wss://api.deepgram.com/v1/listen?model=nova-3&interim_results=true&punctuate=true"
       "&smart_format=true&endpointing=500"   # container (webm/opus) is auto-detected; 0.5 s pause -> speech_final
       + "".join(f"&keyterm={k}" for k in ("W", "X", "Y", "Z", "toss-up", "multiple%20choice",
                                            "short%20answer")))   # hear the choice letters


# Flux: word lag median 0.06 s / p90 0.25 s vs nova-3 0.57 / 1.06 (vod_flux.py). Its messages are TurnInfo, not Results. ?ears=flux
_FLUX = "wss://api.deepgram.com/v2/listen?model=flux-general-en&eot_threshold=0.9&eot_timeout_ms=10000"


@app.websocket("/listen")
async def listen(ws: WebSocket):
    """/read's mic relay: browser audio chunks -> Deepgram -> transcript JSON back. The key stays here."""
    import websockets   # only this route needs it
    if not _key_ok(ws.query_params.get("key", "")):
        return await ws.close(code=1008)
    await ws.accept()
    key = os.environ.get("DEEPGRAM_API_KEY", "")
    if not key:
        await ws.send_text(json.dumps({"type": "Error", "error": "server has no DEEPGRAM_API_KEY"}))
        return await ws.close()
    async with websockets.connect(_FLUX if ws.query_params.get("ears") == "flux" else _DG, additional_headers={"Authorization": f"Token {key}"}) as dg:
        async def up():
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    break
                if m.get("bytes"):
                    await dg.send(m["bytes"])
            await dg.send(json.dumps({"type": "CloseStream"}))

        async def down():
            async for msg in dg:
                await ws.send_text(msg)
        tasks = [asyncio.create_task(up()), asyncio.create_task(down())]
        await asyncio.wait(tasks, timeout=LISTEN_MAX_S, return_when=asyncio.FIRST_COMPLETED)
        for t in tasks:
            t.cancel()
    try:
        await ws.close()
    except Exception:
        pass


_early, _claude, _fits = {}, None, set()
_hints = None      # question-bank words for the transcriber (ears.py), loaded on the first game
CHECKS_MAX = 120     # per question, both streams: caps the spend on /play


def _bonus_client(_c=[]):
    if not _c:
        import anthropic
        _c.append(anthropic.Anthropic())
    return _c[0]


BONUS_BRAIN = "sonnet"     # 118 of 122 recorded bonuses, Opus 116, and faster
RECOGNIZE_S = 6      # /play?recognize=1: answer anyway after this long


@app.websocket("/play")
async def play(ws: WebSocket):
    """One tossup, played on the server where the words arrive first (player.py): browser audio in, {type: heard | check | buzz | answer} out."""
    import time
    import anthropic
    import websockets
    from urllib.parse import quote
    import ears
    import player
    import vod_bench
    import vod_fast
    from vod_quick_call import WAYS
    global _claude, _hints
    if not _key_ok(ws.headers.get("x-lebot-key") or ws.query_params.get("key", "")):
        return await ws.close(code=1008)
    window = 2.2 if ws.query_params.get("window") == "2.2" else 1.5
    await ws.accept()
    key = os.environ.get("DEEPGRAM_API_KEY", "")
    if not key:
        await ws.send_text(json.dumps({"type": "Error", "error": "server has no DEEPGRAM_API_KEY"}))
        return await ws.close()
    if window not in _early:
        _early[window] = await asyncio.to_thread(player.load, window)
    try:                                            # ?read=1.0&win=2.6: how this reader has been: seconds read on after a buzz, seconds from the buzz to the answer
        who = player.reader(float(ws.query_params.get("read", 0)), float(ws.query_params.get("win", 0)))
    except ValueError:
        who = None
    if who and who not in _early:                   # takes a second: this question still gets the default
        _early[who] = _early[window]
        async def fit(who=who):
            _early[who] = await asyncio.to_thread(player.load, window, who)
        _fits.add(k := asyncio.create_task(fit())); k.add_done_callback(_fits.discard)
    _claude = _claude or anthropic.AsyncAnthropic(max_retries=0)
    warm = [asyncio.create_task(_claude.models.retrieve(odds.BRAINS["sonnet"][0], timeout=5)) for _ in range(6)]      # free; opens the connections before the first check
    bar = ws.query_params.get("bar", "")            # ?bar=75: buzz once it is 75% likely to be right (default 88)
    bar = min(95, max(30, int(bar))) / 100 if bar.isdigit() else None
    p, cat, turns, jobs, count = player.Player(_early[who or window], window, strong=bool(ws.query_params.get("strong")), bar=bar), ws.query_params.get("cat", "")[:20], {}, set(), 0
    if ws.query_params.get("recognize"):
        p.run = 1.5                                     # until it is called on, words the reader still says are fair game
    model, _, usd_in, usd_out = odds.BRAINS["sonnet"]
    t0 = time.perf_counter()
    now = lambda: time.perf_counter() - t0
    lock = asyncio.Lock()
    named = None if ws.query_params.get("recognize") else 0.0        # when the reader called on LeBot; it may not answer before that
    closed, latest, base = bool(ws.query_params.get("gate")), "", None      # ?gate=1: nothing is a question until its opening is heard ("physics, short answer") or the client says "open"
    human, bonus = asyncio.Event(), bool(ws.query_params.get("bonus"))
    extra = [] if named == 0.0 else ["LeBot", "incorrect"]

    async def say(**d):
        async with lock:
            await ws.send_text(json.dumps(d))

    explain, explaining = bool(ws.query_params.get("think")), set()

    async def thought(heard, sent):
        """for watching only (?think=1): the same question to the same model once more, asking for a summary of its reasoning. Not on the real checks: the summary makes them .36 s slower"""
        try:
            s = time.perf_counter()
            a = odds.args(model, odds.ASK, heard, cat, 10)
            a["extra_body"] |= {"thinking": {"type": "adaptive", "display": "summarized"}}
            m = await _claude.messages.create(**a)
            text = " ".join(b.thinking for b in m.content if b.type == "thinking").strip()
            if text:
                d = odds.read(m, heard, usd_in, usd_out, s)
                await say(type="thought", t=round(now(), 2), sent=round(sent, 2), text=text[:600], a=d["a"], p=d["p"], usd=d["usd"])
        except Exception as e:
            print("thought:", repr(e)[:200], flush=True)

    async def check(n, quick, heard, sent):
        if explain and not quick and not explaining and not human.is_set():         # one at a time
            explaining.add(k := asyncio.create_task(thought(heard, sent))); k.add_done_callback(explaining.discard)
        c, r = None, {}
        try:
            s = time.perf_counter()
            words = not quick and player.first_item(heard)
            form = words or not quick and player.patterned(heard)
            a = odds.args(*(WAYS["opus5"] if quick else (model, WAYS["think free"][1] if words else player.ASK_FORM if form else odds.ASK)), heard, cat, 8)
            a["extra_body"] |= {"thinking": {"type": "disabled"}} if quick else {}
            r = odds.read(await _claude.messages.create(**a), heard, *((5, 25) if quick else (usd_in, usd_out)), s)
            c = {"t": sent, "lat": now() - sent, "heard": heard, "a": r["a"], "p": r["p"], "quick": quick, "form": form}
        except Exception as e:
            r = {"error": repr(e)[:200]}
        p.out.pop(n, None)
        if c:
            p.result(now(), c)
        await say(type="check", sent=round(sent, 2), t=round(now(), 2), n=len(heard.split()), quick=quick, **r)

    async def turbo(heard, sent):
        """?fast=1: Opus 5.5 in fast mode, a third opinion that comes back .45 s before the thinking one. Heard only when it is 70% sure: right on 123 of 127 such recorded checks (vod_fast.py, vod_latency.py fast)"""
        try:
            s = time.perf_counter()
            r = odds.read(await _claude.messages.create(**vod_fast.ARGS(heard, cat)), heard, 8, 40, s)
        except Exception as e:
            r = {"error": repr(e)[:200]}
        if r.get("p", 0) >= .7:
            p.result(now(), {"t": sent, "lat": now() - sent, "heard": heard, "a": r["a"], "p": float(np.interp(r["p"], [.7, .9, 1], [.92, .96, 1])), "quick": False, "form": False})
        await say(type="check", sent=round(sent, 2), t=round(now(), 2), n=len(heard.split()), quick=False, fast=True, **r)

    _hints = _hints or await asyncio.to_thread(ears.Hints)
    async with websockets.connect(_FLUX + ("&encoding=linear16&sample_rate=16000" if ws.query_params.get("pcm") else "") + "".join("&keyterm=" + quote(w) for w in ears.FORMAT + extra), additional_headers={"Authorization": f"Token {key}"}) as dg:
        async def up():
            nonlocal named, closed, base
            level, raw = 0.0, ws.query_params.get("pcm")
            while (m := await ws.receive())["type"] != "websocket.disconnect":
                if m.get("text") == "go" and p.buzz and named is None:
                    named = now()
                if m.get("text") == "open" and closed:
                    closed, base = False, len(latest)          # the question starts with the next word
                if m.get("text") == "human" and closed:     # what was said so far is no ruling
                    closed, p.text, p.changed = False, latest, now()
                if m.get("text") == "human":            # a person buzzed: only the reader's ruling matters now
                    human.set()
                if m.get("bytes"):
                    if raw:                                 # is the reader talking right now?
                        x = np.frombuffer(m["bytes"][:len(m["bytes"]) // 2 * 2], np.int16).astype(float)
                        loud = float(np.sqrt((x * x).mean())) if len(x) else 0.0
                        if loud > max(150, .25 * level):
                            p.voice = now()
                            level += .05 * (loud - level) if level else loud
                    await dg.send(m["bytes"])

        async def down():
            nonlocal cat, named, closed, latest, base
            hinted, busy, last = None, False, 0.0       # Flux takes one new hint list at a time
            async for raw in dg:
                d = json.loads(raw)
                if d.get("type") in ("ConfigureSuccess", "ConfigureFailure"):
                    busy = False
                if d.get("type") == "Error":
                    return await say(type="Error", error=str(d)[:300])
                if d.get("type") != "TurnInfo":
                    continue
                turns[d["turn_index"]] = d.get("transcript") or ""
                text = " ".join(x for _, x in sorted(turns.items()) if x)
                if not text:
                    continue
                latest = text = player.tidy(text)
                if ws.query_params.get("gate") and not p.buzz and not human.is_set():
                    at = player.opening(text)
                    if at is not None and (closed or base is None or at > base + 25):       # a new opening: what came before was talk
                        closed, base = False, at
                        p.plan.clear(); p.out.clear()
                    if closed:
                        continue
                text = player.from_head(text[base or 0:])
                if p.buzz and named is None and player.recognized(p.buzz["heard"], text):
                    named = now()
                cat = next((c for rx, c in vod_bench.CATS if re.search(rx, " ".join(text.split()[:6]), re.I)), cat)
                new = text != p.text
                p.hear(now(), text)
                if new and not busy and now() - last > .5 and (w := _hints.words(text, cat)) and w != hinted:
                    hinted, busy, last = w, True, now()
                    await dg.send(json.dumps({"type": "Configure", "keyterms": w + ears.FORMAT[-4:] + extra}))
                if new:
                    await say(type="heard", t=round(now(), 2), text=text)

        async def ruling():
            """after an answer: the reader says correct or incorrect. It must open an utterance and stay unchanged for a moment, so the question's own words don't count"""
            if human.is_set() and ws.query_params.get("pcm"):          # buzzed mid-question: its last words are still on their way ("which correct term"), so first real silence, then the transcript catching up
                t = now()
                while now() - max(t, p.voice, p.changed) < .7:
                    await asyncio.sleep(.02)
            text, at, start = p.text, now(), len(p.text.split())
            while True:
                if p.text != text:
                    if now() - at >= .7:
                        start = len(text.split())
                    text, at = p.text, now()
                v = player.verdict(text.split()[start:])
                if v is not None and now() - at >= .4:
                    return await say(type="verdict", right=v, t=round(now(), 2))
                await asyncio.sleep(.02)

        async def whole_bonus():
            """a bonus is LeBot's alone: hear all of it, think, answer. Starts over if the reader goes on"""
            job, asked = None, ""
            while not human.is_set():
                quiet = now() - p.changed
                if p.text != asked and quiet >= .8 and player.O.started(p.text):
                    if job:
                        job.cancel()
                    asked = p.text
                    job = asyncio.create_task(asyncio.to_thread(odds.ask, _bonus_client(), asked, cat, BONUS_BRAIN, True))
                    jobs.add(job)
                if job and job.done() and asked == p.text and quiet >= 1.5:
                    c = {"a": "UNKNOWN", "p": 0} if job.exception() else job.result()
                    await say(type="answer", t=round(now(), 2), guess=c["a"], p=c["p"], quick=False)
                    break
                await asyncio.sleep(.02)
            return await ruling()

        async def clock():
            nonlocal count, named
            if bonus:
                return await whole_bonus()
            told, drafted = False, None
            while True:
                t = now()
                if human.is_set():
                    return await ruling()
                if turns:
                    p.tick(t)
                if p.buzz and not told:
                    told = True
                    await say(type="buzz", t=round(p.buzz["t"], 2), why=p.buzz["why"], heard=p.buzz["heard"], finished=player.finished(p.buzz))
                if (heard := p.want(t)) and count < CHECKS_MAX:
                    if ws.query_params.get("fast"):
                        j = asyncio.create_task(turbo(heard, t)); jobs.add(j); j.add_done_callback(jobs.discard)
                    for quick in (True, False):
                        count += 1
                        p.out[count] = t
                        j = asyncio.create_task(check(count, quick, heard, t))
                        jobs.add(j)
                        j.add_done_callback(jobs.discard)
                if p.buzz and named is None:
                    if t < p.buzz["t"] + RECOGNIZE_S:
                        back = [c for c in p.plan if c["t"] <= p.buzz["t"] + p.run]
                        best = p.locked() or back and player.newest(back)
                        if best and (g := player.letter(best["a"]) or best["a"]) != drafted:
                            drafted = g
                            await say(type="draft", guess=g)
                        await asyncio.sleep(.02); continue
                    named = t                               # nobody called on it, or the transcriber missed it
                if p.buzz and named:
                    p.window = max(window, named - p.buzz["t"] + .6)
                if p.buzz and (c := p.answer(t)):
                    await say(type="answer", t=round(t, 2), guess=player.letter(c["a"]) or c["a"], p=c["p"], quick=c["quick"])
                    return await ruling() if extra else None
                if p.buzz and t > max(p.buzz["t"], named) + 6:
                    await say(type="answer", t=round(t, 2), guess="UNKNOWN", p=0, quick=False)
                    return await ruling() if extra else None
                await asyncio.sleep(.02)
        tasks = [asyncio.create_task(x()) for x in (up, down, clock)]
        done, _ = await asyncio.wait(tasks, timeout=900 if ws.query_params.get("recognize") else LISTEN_MAX_S, return_when=asyncio.FIRST_COMPLETED)      # Discord: people talk for minutes between questions
        failed = next((t.exception() for t in done if t.exception()), None)
        for t in [*tasks, *jobs, *warm, *explaining]:
            t.cancel()
        await asyncio.gather(*tasks, *jobs, *warm, *explaining, return_exceptions=True)
    try:
        if failed:
            await say(type="Error", error=repr(failed)[:300])
        await ws.close()
    except Exception:
        pass


RELISTEN_MAX = 2_000_000   # ~2 min of browser opus; a tossup is ~15 s (~130 KB)


@app.post("/relisten")
async def relisten(request: Request):
    """/read's answer step: re-transcribe the question's audio so far in batch mode. With the whole clip as context
    Deepgram fixes what streaming dropped or garbled ("y, fetch" streamed as "y, z"). ~0.2-0.5 s; capped at 1.2 s so
    the 2 s answer window survives — "" means use the streaming text."""
    import httpx
    key = os.environ.get("DEEPGRAM_API_KEY", "")
    if not key or int(request.headers.get("content-length") or 0) > RELISTEN_MAX:
        return {"text": ""}
    audio = bytearray()
    async for chunk in request.stream():   # enforce the cap while reading, not after buffering it all
        audio += chunk
        if len(audio) > RELISTEN_MAX:
            return {"text": ""}
    if not audio:
        return {"text": ""}
    audio = bytes(audio)
    try:
        async with httpx.AsyncClient(timeout=1.2) as c:
            r = await c.post("https://api.deepgram.com/v1/listen?model=nova-3&smart_format=true&punctuate=true"
                             + "".join(f"&keyterm={k}" for k in ("W", "X", "Y", "Z")), content=audio,
                             headers={"Authorization": f"Token {key}", "Content-Type": "audio/webm"})
        return {"text": r.json()["results"]["channels"][0]["alternatives"][0]["transcript"]}
    except Exception:
        return {"text": ""}


@app.get("/tokyo-night.css")
def tokyo_css():
    return HTMLResponse(Path("tokyo-night.css").read_text(), media_type="text/css")


_watch = json.loads(Path("watch_questions.json").read_text())   # held-out Stanford SA tossups + human buzzes


@app.get("/questions/watch")
def watch_questions():
    return {"questions": _watch}


@app.get("/questions/nsba4")
def nsba4_questions():
    return {"questions": _nsba4}


def _client_ip(request: Request) -> str:
    # Only Caddy (localhost) talks to uvicorn, so its X-Forwarded-For is trustworthy.
    xff = request.headers.get("x-forwarded-for", "")
    return xff.split(",")[0].strip() or (request.client.host if request.client else "unknown")


@app.post("/upload")
async def upload_packet(
    request: Request,
    tournament: str = Form(...),
    file: UploadFile = File(...),
    submitter: str = Form(""),
):
    """JSON API for the packet-submit form on scibowl.live (cross-origin; CORS is open)."""
    try:
        upload.check_rate(_client_ip(request))  # reject floods before reading the body
        # Bound memory to the cap even if Content-Length lies (uvicorn spools the body to disk;
        # we only pull it into RAM up to MAX_BYTES). ponytail: add streaming middleware if abused.
        if file.size is not None and file.size > upload.MAX_BYTES:
            raise upload.UploadError("File too large (max 30 MB).")
        data = b""
        while chunk := await file.read(1024 * 1024):
            data += chunk
            if len(data) > upload.MAX_BYTES:
                raise upload.UploadError("File too large (max 30 MB).")
        dest = upload.save_upload(file.filename, data, tournament)
    except upload.UploadError as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
    upload.notify_sage(dest, len(data), tournament, submitter)
    return {"ok": True, "filename": dest.name,
            "message": f"Received “{dest.name}”. It'll be reviewed and added soon."}


@app.post("/analyze")
def analyze(req: AnalyzeReq):
    if req.brain:
        if req.brain not in odds.BRAINS:
            raise HTTPException(400, "unknown brain")
        d = odds.ask(answerer._get_client(), req.prefix, req.category, req.brain, req.bonus)
        return {"guess": d["a"], "reasoning": d.get("work", ""), "mode": "odds", "agrees": None, "p_jev": None, "p_gate": d["p"],
                "gate_T": odds.BRAINS[req.brain][1], "gate_buzz": d["buzz"], "ms": d["ms"], "usd": d["usd"], "stop": d["stop"], "out": d["out"]}
    if req.fast:  # low-latency live path: Sonnet lean + independent Haiku confirm, no verbose/calc
        if req.final and not answerer.is_mc(req.prefix) and (
                answerer.is_computational(req.prefix, req.category)
                or (jev.qtype_ready(req.prefix, req.category)[0] or 0) >= 0.5):
            # full send may have buzzed before the ask: bet on the most likely asked quantity (MLE)
            guess = answerer.quick_compute(req.prefix, req.category,
                                           bet=req.mode == "full" and not answerer.asked_yet(req.prefix))
            return {"guess": guess, "reasoning": "", "mode": "quick-compute", "agrees": None, "p_jev": None,
                    "p_gate": None, "gate_T": None, "gate_buzz": False}
        if answerer.mc_past_y(req.prefix):
            # MC with Y being read: always buzz (top-player strategy); the overread re-answer refines the letter
            guess = answerer.mc_commit(req.prefix, req.category)
            return {"guess": guess, "reasoning": "", "mode": "mc-commit", "agrees": None, "p_jev": None,
                    "p_gate": 1.0, "gate_T": None, "gate_buzz": True}
        _t, force, need_agree = MODES.get(req.mode, MODES["balanced"])
        mc = answerer.is_mc(req.prefix)
        # Jev first (~0.1 s): a calculation needs no running guess, so answer at Jev speed and skip Sonnet's ~1 s
        # (and its tokens) — only recall tossups pay for the guess.
        p_calc, ready, setup = jev.qtype_ready(req.prefix, req.category) if not mc else (None, None, None)
        guess = haiku = mode = None
        if p_calc is None:   # Jev down: fall back to "numbers present"
            p_calc = 1.0 if (not mc and answerer.is_computational(req.prefix, req.category)) else 0.0
        if p_calc < 0.5:
            # Judge the LATEST COMPLETED guess against the words heard since, at Jev speed (~0.15 s), while Sonnet
            # re-guesses (~1 s). When the running guess is right it has usually settled a few ticks earlier, so the
            # buzz lands ~3 words sooner than waiting for a fresh guess (held out: median 76% -> 71% of the stem,
            # same accuracy — the inputs to Jev are the same, only sooner).
            prev = _latest_guess(req)
            f_guess = _EX.submit(answerer.anticipate_fast_confirm, req.prefix, req.category, n=1, force=force,
                                 haiku=need_agree)
            if prev and not need_agree and not req.final:   # confident mode needs Haiku's agreement; the answer step
                                                           # wants the freshest guess, not the stale one
                traj = sorted(((h.words - 1, h.guess) for h in req.history if h.words
                               and h.guess and h.guess.upper() != "UNKNOWN"), key=lambda t: t[0])
                p_prev = jev.p_correct(req.prefix, req.category, traj)
                g0 = _gate(prev, {"p_jev": p_prev, "agrees": None}, req.mode, req.prefix)
                if g0["gate_buzz"]:
                    return {"guess": prev, "reasoning": "", "mode": "recall", "stability_run": 0, "churn": 0,
                            "frac": 0, "p_buzz": p_prev, "p_jev": p_prev, "buzzes": True, "haiku_vote": None,
                            "agrees": None, "stale": True, **g0}
            guess, haiku, mode = f_guess.result()
            p_known = p_prev if prev and not need_agree and not req.final and _norm(guess) == _norm(prev) else None
        else:
            # calculation: never buzz on a guessed topic — only once it's computable; the client then asks for
            # the answer (final=true -> Opus quick-compute x3 in the window)
            if req.final:   # the answer step never returns "pending": compute it (Jev may call it calc even
                            # when the digit/number-word check doesn't, e.g. "three charges q, q, and -q")
                guess = answerer.quick_compute(req.prefix, req.category,
                                               bet=req.mode == "full" and not answerer.asked_yet(req.prefix))
                return {"guess": guess, "reasoning": "", "mode": "quick-compute", "agrees": None, "p_jev": None,
                        "p_gate": None, "gate_T": None, "gate_buzz": False}
            # preset: a unit announced before the ask. Solve silently (one shared solve per cue, however many words tick
            # past meanwhile) and buzz only with an agreed answer in hand.
            cue = answerer.unit_cue(req.prefix) if req.mode != "confident" else None
            if cue:
                guess = _cue_solve(cue, req.category)
                if guess:
                    return {"guess": guess, "reasoning": "", "mode": "calc-cue", "agrees": None, "p_jev": ready,
                            "p_calc": round(p_calc, 2), "p_gate": CUE_P, "gate_T": None, "gate_buzz": True}
            t = CALC_T.get(req.mode, 1.01)
            fire = ready is not None and ready >= t
            if req.mode == "full" and not fire and setup is not None and setup >= SETUP_T:
                ready, fire = setup, True   # full send: bet on the most likely ask (held out: 52% right @ ~67%)
            return {"guess": "…" if fire else "UNKNOWN", "reasoning": "", "mode": "calc-ready" if fire else "calc-wait",
                    "agrees": None, "p_jev": ready, "p_calc": round(p_calc, 2), "p_gate": ready, "gate_T": t,
                    "gate_buzz": fire}
        guess = _mc_letter(guess, req.prefix)
        buzz = _buzz_features(req, guess, mode, haiku, p_known)
        return {"guess": guess, "reasoning": "", **buzz, **_gate(guess, buzz, req.mode, req.prefix)}
    # Run both in parallel — Sonnet verbose is already the latency bottleneck,
    # so using its answer costs nothing. Haiku votes give stability features + agreement.
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_haiku = ex.submit(answerer.anticipate_best, req.prefix, req.category, 3)
        f_verbose = ex.submit(answerer.anticipate_sa_verbose, req.prefix, req.category)
        haiku_guess, mode = f_haiku.result()
        reasoning, sonnet_guess = f_verbose.result()

    if mode in ("calc", "seq"):
        guess = _mc_letter(haiku_guess, req.prefix)  # map a computed value to its MC letter
    elif sonnet_guess and sonnet_guess.upper() != "UNKNOWN":
        guess = sonnet_guess
    else:
        guess = haiku_guess

    buzz = _buzz_features(req, guess, mode, haiku_guess)
    reasoning = _reason_text(mode, reasoning)
    return {"guess": guess, "reasoning": reasoning, **buzz}


def _reason_text(mode, reasoning):
    # For calc/seq, prefer the verbose model's actual explanation (computed in parallel) over
    # a canned line — it walks through the calculation. Fall back to the canned text only if
    # the verbose call produced nothing.
    if mode == "seq":
        return reasoning or "Solved deterministically from a known canonical ordering."
    if mode == "calc":
        return reasoning or "Computed via Python sandbox."
    return reasoning


# mode -> (Jev threshold, Sonnet always guesses, Haiku must agree). Jev owns the buzz, so the guesser should
# surface its best guess instead of abstaining. Held out (120 Qs, median buzz point / acc):
#   full      always-guess, Jev>=0.6  -> @49%, 51%   (a gamble)
#   balanced  always-guess, Jev>=0.8, and only once the question has asked (PRE_ASK_T) -> @76%, 84%
#   confident cautious + Haiku agrees -> @86%, 89%   (563 Qs)
MODES = {"full": (0.6, True, False), "balanced": (0.8, True, False), "confident": (0.8, False, True)}


SETUP_T = 0.3            # full send: buzz once the calc setup is complete, before the ask
# calc readiness threshold per mode. Balanced/confident never buzz on readiness mid-read: the client buzzes at the
# sentence's end ("?" + pause) and computes there. Rehearsal: "What is the value of 43 squared" read 0.98 ready on a
# mid-sentence pause ("... minus 33 squared" was still coming) -> 1849. Held out, readiness fires late anyway (springs:
# word 44/46), so this costs ~nothing; full send keeps the gamble (readiness >= 0.5, setup-complete MLE bets).
CALC_T = {"full": 0.5, "balanced": 1.01, "confident": 1.01}
CUE_P = 0.92    # how often an answer solved at the unit cue is right (answerer.unit_cue)
_cue_jobs, _cue_lock = {}, threading.Lock()


def _cue_solve(cue, category):
    """2-of-3 agreed answer for the question cut at its unit cue, else None."""
    k = _norm(cue)
    with _cue_lock:
        if k not in _cue_jobs:
            if len(_cue_jobs) > 200:
                _cue_jobs.clear()
            _cue_jobs[k] = _EX_CUE.submit(answerer.quick_compute_agreed, cue, category)
        job = _cue_jobs[k]
    try:
        return job.result(timeout=4)
    except Exception:
        return None


PRE_ASK_T = 0.95   # before the question asks anything, only near-certain buzzes (balanced/confident)


def _gate(guess: str, buzz: dict, mode: str, prefix: str = ""):
    """The live buzz decision is Jev's alone: P(Sonnet's running guess is right, given the question so far).
    Sonnet then gets the ~2 s answer window to finalize (live.py)."""
    t, _force, need_agree = MODES.get(mode, MODES["balanced"])
    if mode != "full" and not answerer.asked_yet(prefix):
        t = max(t, PRE_ASK_T)
    p = buzz["p_jev"]
    named = bool(guess and guess.upper() != "UNKNOWN")
    ok = named and p is not None and p >= t and (bool(buzz["agrees"]) or not need_agree)
    if answerer.is_mc(prefix) and not (answerer._MC_OPT.search(prefix) and re.fullmatch(r"[WXYZ]", (guess or "").strip().upper())):
        ok = False   # MC answer must be a choice letter: free-text MC buzzes (incl. stale ones after W) went 0/4 in rehearsal
    return {"p_gate": p, "gate_T": t, "gate_buzz": ok}


def _latest_guess(req: AnalyzeReq):
    """The most recent named guess the client has heard back, if it's recent (overlapping ticks run ~3 words behind)."""
    named = [h for h in req.history if h.guess and h.guess.upper() != "UNKNOWN" and h.words]
    if not named:
        return None
    last = max(named, key=lambda h: h.words)
    return last.guess if len(req.prefix.split()) - last.words <= 8 else None


def _buzz_features(req: AnalyzeReq, guess: str, mode: str, haiku_guess: str, p_known=None):
    """Shared buzzer feature computation used by both endpoints. p_known: Jev's P for this guess, already fetched."""
    words_heard = len(req.prefix.split())
    total = max(req.total_words, words_heard)
    frac = words_heard / total
    is_unk = not guess or guess.upper() == "UNKNOWN"
    is_calc = 1.0 if mode in ("calc", "seq") else 0.0
    all_guesses = [h.guess for h in req.history] + [guess]
    run = 0
    if not is_unk:
        for g in reversed(all_guesses):
            if g and g.upper() != "UNKNOWN" and _norm(g) == _norm(guess):
                run += 1
            else:
                break
    seen = {_norm(g) for g in all_guesses if g and g.upper() != "UNKNOWN"}
    churn = len(seen)
    cat_vec = [1.0 if req.category == c else 0.0 for c in CATS]
    feats = np.array([[frac, 0.0 if is_unk else 1.0, float(run), float(churn),
                       np.log1p(total), is_calc] + cat_vec])
    traj = [] if is_unk else [((h.words - 1) if h.words else None, h.guess) for h in req.history
                              if h.guess and h.guess.upper() != "UNKNOWN"] + [(words_heard - 1, guess)]
    if p_known is not None:
        p, p_jev = float(_clf_jev.predict_proba(np.append(feats, [[p_known]], axis=1))[0, 1]), p_known
    else:
        p, p_jev = _p_buzz(feats, req.prefix, req.category, traj)
    haiku_no_guess = not haiku_guess or haiku_guess.upper() == "UNKNOWN"
    agrees = _norm(haiku_guess) == _norm(guess) if not is_unk and not haiku_no_guess else None
    # Both models have guesses but disagree → penalize confidence
    if agrees is False:
        p *= 0.6
    # Hard gate: Haiku UNKNOWN = stem incomplete, don't buzz regardless of P
    return dict(mode=mode, stability_run=run, churn=churn, frac=round(frac, 3),
                p_buzz=round(p, 3), p_jev=p_jev, buzzes=p >= BUZZ_T and run >= 2 and not haiku_no_guess,
                haiku_vote=haiku_guess, agrees=agrees)


class FullReq(BaseModel):
    stem: str
    category: str = "BIOLOGY"
    options: list[str] | None = None  # 4 options W/X/Y/Z -> multiple-choice letter mode
    stride: int = 1  # per-word by default; parallel so wall-clock time is the same


MC_LETTERS = ["W", "X", "Y", "Z"]


def _prefer_qualified(calc_ans, verbose_ans):
    """The calculator does exact arithmetic but strips physical qualifiers — a current's
    direction, a vector's sign, "into the junction". A bare "2" then matches the wrong MC
    option ("2 out" vs "2 in"). If the reasoning answer contains the SAME number and adds
    a qualifier, prefer it (keeps calc's magnitude, restores the direction)."""
    if not verbose_ans or verbose_ans.upper() == "UNKNOWN":
        return calc_ans
    if calc_ans and re.fullmatch(r"[\d/.,\s\-]+", calc_ans):  # calc answer is a bare number
        cnum = re.sub(r"\D", "", calc_ans)
        if cnum and cnum in re.sub(r"\D", "", verbose_ans) and \
           len(verbose_ans.split()) > len(calc_ans.split()):
            return verbose_ans
    return calc_ans


def _value_steps(category, words, total, indices):
    """Anticipate the ANSWER VALUE over stem prefixes (blind to any options — the way a
    player hears the stem before the choices). Returns the per-prefix trajectory with the
    calibrated LR-buzzer P. Shared by short-answer and MC (the stem phase is identical)."""
    def one(widx):
        prefix = " ".join(words[:widx])
        with ThreadPoolExecutor(max_workers=3) as ex:
            fs = ex.submit(answerer.anticipate_best, prefix, category, 3)      # Sonnet + calc
            fv = ex.submit(answerer.anticipate_sa_verbose, prefix, category)   # Sonnet verbose
            fk = ex.submit(answerer._vote,                                     # INDEPENDENT Haiku
                           answerer.anticipate_sa(prefix, category, n=3, model=answerer.FAST))
            sonnet_best, mode = fs.result()
            reasoning, sonnet_guess = fv.result()
            haiku = fk.result()
        if mode == "seq":
            guess = sonnet_best
        elif mode == "calc":
            guess = _prefer_qualified(sonnet_best, sonnet_guess)
        elif sonnet_guess and sonnet_guess.upper() != "UNKNOWN":
            guess = sonnet_guess
        else:
            guess = sonnet_best
        # cross-model agreement: exact answers (calc/seq) are self-verified; otherwise an
        # INDEPENDENT Haiku vote must confirm Sonnet — the correctness signal that separates
        # premature guesses ("apoptosis") from settled ones (both models say "caspases").
        if mode in ("calc", "seq"):
            agrees = True
        else:
            agrees = bool(guess and guess.upper() != "UNKNOWN" and haiku
                          and haiku.upper() != "UNKNOWN" and _norm(haiku) == _norm(guess))
        return {"widx": widx, "guess": guess, "mode": mode, "haiku_vote": haiku,
                "agrees": agrees, "reasoning": _reason_text(mode, reasoning)}

    with ThreadPoolExecutor(max_workers=min(len(indices), 20)) as ex:
        raw = sorted(ex.map(one, indices), key=lambda r: r["widx"])

    prev_n, run, seen, steps, traj, jobs = None, 0, set(), [], [], []
    for r in raw:
        guess = r["guess"]
        is_unk = not guess or guess.upper() == "UNKNOWN"
        ng = _norm(guess)
        if is_unk:
            run, prev_n = 0, None
        elif ng == prev_n:
            run += 1
        else:
            run, prev_n = 1, ng
        if not is_unk:
            seen.add(ng)
            traj.append((r["widx"] - 1, guess))
        churn = len(seen)
        frac = r["widx"] / total
        cat_vec = [1.0 if category == c else 0.0 for c in CATS]
        feats = np.array([[frac, 0.0 if is_unk else 1.0, float(run), float(churn),
                           np.log1p(total), 1.0 if r["mode"] in ("calc", "seq") else 0.0] + cat_vec])
        jobs.append((feats, " ".join(words[:r["widx"]]), category, [] if is_unk else list(traj)))
        steps.append({**r, "phase": "stem", "stability_run": run, "churn": churn, "frac": round(frac, 3)})
    with ThreadPoolExecutor(max_workers=min(len(jobs), 20) or 1) as ex:
        probs = list(ex.map(lambda j: _p_buzz(*j), jobs))
    for s, r, (p, p_jev) in zip(steps, raw, probs):
        # buzz when confident (P) AND cross-model confirmed (Haiku independently agrees with
        # Sonnet) — agreement replaces the stability gate: it's a stronger correctness signal
        # and lets a question that only settles on its last word still buzz.
        s.update(p_buzz=round(p, 3), p_jev=p_jev, buzzes=p >= BUZZ_T and r["agrees"])
    return steps


def _mc_epilogue(req: FullReq, stem_steps, total):
    """After the stem, the moderator reads the four choices W→X→Y→Z in order. The bot has
    already anticipated a VALUE from the stem; now it maps that value onto a letter and
    buzzes the moment the matching choice is read. If it already committed (buzzed) during
    the stem, that stem buzz stands and the options just confirm the letter."""
    opts = req.options
    # For W/X/Y/Z MC, do NOT commit mid-stem: the choices are read AFTER the stem. Some
    # questions ("which of these is NOT X", "which best describes...") can only be answered
    # by REASONING OVER THE CHOICES, not by anticipating a value — so the authoritative
    # answer is guess() over the full stem + all four choices. The stem value-anticipation
    # is kept only to show what the bot was thinking as it listened.
    for s in stem_steps:
        s["buzzes"] = False
    stem_value = next((s["guess"] for s in reversed(stem_steps)
                       if s["guess"] and s["guess"].upper() != "UNKNOWN"), None)

    # 1. If the bot anticipated a concrete value (recall/compute), match it to a choice.
    matched, conf, votes = None, 0.0, []
    if stem_value:
        for k, text in enumerate(opts):
            if answerer.judge(stem_value, text, local=False):
                matched, conf = MC_LETTERS[k], 1.0
                break
    # 2. Otherwise the answer must be SELECTED by reasoning over the choices themselves
    #    ("which of these is NOT X", "which best describes...") -> guess over all options.
    if not matched:
        votes = answerer.guess(req.stem, opts, req.category, n=5)
        matched, conf = answerer.consensus_debiased(votes, req.stem, opts)
        if matched and conf < 0.5:
            matched = None

    option_steps = []
    for k, (L, text) in enumerate(zip(MC_LETTERS, opts)):
        is_match = (L == matched)
        option_steps.append({
            "widx": total + k + 1, "phase": "option", "letter": L, "option": text,
            "guess": f"{L} — {text}" if is_match else (stem_value or text),
            "matches": is_match, "buzzes": is_match, "mode": "option",
            "p_buzz": round(conf, 3) if is_match else 0.0,
            "stability_run": 0, "churn": 0, "frac": 1.0, "reasoning": "",
            "haiku_vote": "".join(v[0] if v and v[0] in MC_LETTERS else "." for v in votes),
            "agrees": None,
        })

    return {
        "mode": "mc", "options": opts, "answer_value": stem_value, "matched_letter": matched,
        "mc_conf": round(conf, 3), "committed_widx": None,
        "steps": stem_steps + option_steps, "total_words": total, "stem_words": total,
    }


@app.post("/analyze-full")
def analyze_full(req: FullReq):
    """Process a complete stem in parallel. Returns the full trajectory as JSON.

    For MC, the stem is anticipated as a VALUE (blind to the choices, as in a real match),
    then an option-reveal epilogue maps that value to a letter."""
    words = req.stem.split()
    if not words:
        return {"steps": [], "total_words": 0}
    total = len(words)
    indices = list(range(req.stride, total + 1, req.stride))
    if not indices or indices[-1] < total:
        indices.append(total)

    steps = _value_steps(req.category, words, total, indices)
    if req.options and len(req.options) == 4:
        return _mc_epilogue(req, steps, total)
    return {"steps": steps, "total_words": total}


def _sse(obj):
    return f"data: {json.dumps(obj)}\n\n"


@app.post("/analyze-stream")
def analyze_stream(req: AnalyzeReq):
    """Streaming version: yields 'guess' at ~0.4s, 'buzz' shortly after, 'reasoning' last."""
    def generate():
        with ThreadPoolExecutor(max_workers=1) as ex:
            f_haiku = ex.submit(answerer.anticipate_best, req.prefix, req.category, 3)

            sonnet_guess = None
            for event, value in answerer.stream_answer(req.prefix, req.category):
                if event == "answer":
                    sonnet_guess = value
                    yield _sse({"type": "guess", "guess": value})

                    # Haiku is usually done by now — brief wait at most
                    haiku_guess, mode = f_haiku.result()
                    # Calc answer is exact: override Sonnet for those
                    final_guess = haiku_guess if mode in ("calc", "seq") else (sonnet_guess or haiku_guess)
                    if final_guess != sonnet_guess:
                        yield _sse({"type": "guess", "guess": final_guess})

                    buzz = _buzz_features(req, final_guess, mode, haiku_guess)
                    yield _sse({"type": "buzz", **buzz})

                elif event == "reasoning":
                    reasoning = value if (sonnet_guess or "").upper() != "UNKNOWN" else ""
                    yield _sse({"type": "reasoning", "reasoning": reasoning})

        yield _sse({"type": "done"})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
