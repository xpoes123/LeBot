"""LeBot in a Discord call: it listens to the reader, buzzes with a sound, says its answer, and keeps score. Tossups only.
  /duel    you read; LeBot joins your voice channel. Humans buzz with the button
  /stop             leave
All the thinking is the server's /play (player.py). This only moves audio and buttons.
Env (.env): DISCORD_TOKEN, LEBOT_KEY, LEBOT_URL, DEEPGRAM_API_KEY (spoken answers; without it the answer is text only).
  python bot.py            python bot.py check clip.wav [tossup|bonus|human]   (with a mode: also waits to be called on and for the ruling; no Discord: encrypts a recording like Discord does, runs it through the receiver and /play)
Pycord's own voice receiving is marked broken (issue 3139), so Ears reads the call's packets itself."""
import asyncio
import collections
import io
import json
import logging
import os
import re
import struct
import sys
import time
from pathlib import Path

import davey
import discord
import httpx
import nacl.secret
import numpy as np
import websockets

for line in Path(__file__).with_name(".env").read_text().splitlines():
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())
URL = os.environ.get("LEBOT_URL", "https://lebot.djiang.xyz")
GUILD = 1477512815580545197        # the only server it answers in: the bot is public and every question costs money
WINDOW = 1.5
QUIET_LEAVE_S = 1200
SILENCE = b"\xf8\xff\xfe"
WHY = {"sure": "sure of the answer", "early": "expects to have it in time", "last item": "last item started", "heard choice": "heard its choice", "both agree": "both models agree", "steady": "its answer is holding", "choice Z": "choice Z started",
       "question mark": "question over", "pause": "reader stopped"}
TYPED = re.compile(r"(?i)\W*b(?:u+z+)?\W*")               # b, buzz, BUZZZ!
log = logging.getLogger("lebot")


def to16k(pcm):
    """48 kHz stereo -> 16 kHz mono"""
    x = np.frombuffer(pcm, np.int16).reshape(-1, 2).mean(1)
    return x[:len(x) // 3 * 3].reshape(-1, 3).mean(1).astype(np.int16).tobytes()


class Ears:
    """Voice packets of a call -> per person 16 kHz audio. on_audio(user id, bytes) is called from the socket thread."""
    def __init__(self, key, users, dave, on_audio):
        self.key, self.users, self.dave, self.on_audio = key, users, dave, on_audio      # key(), users() {ssrc: user}, dave() -> session or None: all change on reconnect
        self.dec, self.last, self.n = {}, {}, collections.Counter()

    def unwrap(self, d):
        """transport layer (aead_xchacha20_poly1305_rtpsize) -> (ssrc, sequence, payload)"""
        head = 12 + 4 * (d[0] & 15)
        ext = 4 * struct.unpack_from(">H", d, head + 2)[0] if d[0] & 16 else 0
        head += 4 if d[0] & 16 else 0
        x = nacl.secret.Aead(self.key()).decrypt(d[head:-4], d[:head], d[-4:] + bytes(20))[ext:]
        if d[0] & 32 and x:
            x = x[:-x[-1]]
        return struct.unpack_from(">I", d, 8)[0], struct.unpack_from(">H", d, 2)[0], x

    def packet(self, d):
        if len(d) < 32 or d[0] >> 6 != 2 or d[1] & 127 != 120:
            return
        try:
            self.n["packets"] += 1
            ssrc, seq, x = self.unwrap(bytes(d))
            user, s = self.users().get(ssrc), self.dave()
            if not user:
                self.n["unknown speaker"] += 1; return
            if x == SILENCE:
                return
            if s is not None and s.protocol_version and not s.ready:
                self.n["encryption not ready"] += 1; return
            if s is not None and s.ready:
                x = s.decrypt(user, davey.MediaType.audio, x)
            if self.last.get(ssrc) is not None and not 0 < (seq - self.last[ssrc]) % 65536 < 32768:
                return                              # a repeat, or too late to use
            self.last[ssrc] = seq
            if ssrc not in self.dec:
                self.dec[ssrc] = discord.opus.Decoder()
            self.on_audio(user, to16k(self.dec[ssrc].decode(x, fec=False)))
            self.n["heard"] += 1
        except Exception as e:
            self.n[f"failed: {type(e).__name__} {e}"[:90]] += 1


GAMES = Path.home() / "data/lebot/games"       # one file per game, every event, for replays. Players' names are in them: never public as they are
RIVAL = json.loads((Path(__file__).parent / "rival.json").read_text())       # points per tossup and how often the humans are first, by LeBot's bar and their speed; from replays (STATUS.md)


def best_bar(seen):
    """seen: [(LeBot's bar, "LeBot" | "right" | "wrong")], who had the first buzz of each tossup so far -> the bar worth most against opponents who are probably this fast and this accurate"""
    post = np.outer([.15, .35, .25, .15, .1], [.3, .4, .3])
    first, right = np.array(RIVAL["human_first"]), np.array(RIVAL["right"])
    for bar, who in seen[-20:]:
        f = first[int(np.argmin(np.abs(np.array(RIVAL["bars"]) - bar)))]
        post = post * (f if who != "LeBot" else 1 - f)[:, None] * (right if who == "right" else 1 - right if who == "wrong" else 1)
        post /= post.sum()
    return RIVAL["bars"][int(np.argmax((np.array(RIVAL["points"]) * post).sum((1, 2))))]


NOT_QUESTION = re.compile(r"(?i)\s*\b(?:interrupt\w*|le ?b\w*|lab\w*|lob\w*).*$", re.S)            # what a reader says on hearing the beep


class Question:
    """One reading: reader audio in, on_event(message) out for every message of /play. mode: tossup | bonus | human (only listens for the reader's ruling)"""
    def __init__(self, on_event, mode="tossup", wait=True, strong=False, think=False, gate=False, bar=None, fast=False, reads=None):
        self.fast, self.reads = fast, reads             # reads: (s read on after a buzz, s to the answer) of this reader so far
        self.strong, self.think, self.gate, self.bar = strong, think, gate, bar
        self.buf, self.heard_at, self.on_event, self.mode, self.wait = collections.deque(), None, on_event, mode, wait       # wait: answer only when called on, then listen for the ruling
        self.text, self.logged, self.ws, self.done = "", False, None, mode == "human"
        self.level, self.voice_at = 0.0, 0.0            # how loud the reader usually is, when they last spoke

    def feed(self, pcm):
        self.buf.append(pcm); self.heard_at = time.monotonic()
        x = np.frombuffer(pcm, np.int16).astype(float)
        loud = float(np.sqrt((x * x).mean())) if len(x) else 0
        if loud > max(150, .25 * self.level):
            self.voice_at = self.heard_at
            self.level += .05 * (loud - self.level) if self.level else loud

    async def called_on(self):
        """after the buzz: the reader falls silent, then says something short. That is LeBot's name, however the transcriber spells it; no need to wait for the text"""
        await asyncio.sleep(.5)                         # the beep may come back through the reader's microphone
        quiet, began = False, None
        while not self.done:
            now, talking = time.monotonic(), time.monotonic() - self.voice_at < .15
            if not quiet:
                quiet = now - self.voice_at >= .3
            elif talking:
                began = began or now
            elif began:
                if self.voice_at - began >= .12:        # shorter is a click
                    log.info("called on (voice)")
                    self.go_at = began
                    return await self.tell("go")
                began = None
            await asyncio.sleep(.02)

    async def tell(self, word):
        if word == "human":
            self.mode, self.done = "human", True
        if self.ws:
            try:
                await self.ws.send(word)
            except websockets.ConnectionClosed:
                pass

    async def run(self):
        async with websockets.connect(f"ws{URL[4:]}/play?pcm=1&window={WINDOW}{'&recognize=1' * self.wait}{'&bonus=1' * (self.mode == 'bonus')}{'&strong=1' * self.strong}{'&fast=1' * self.fast}{'&think=1' * self.think}{'&gate=1' * self.gate}{f'&bar={self.bar}' if self.bar else ''}{'&read=%.2f&win=%.2f' % self.reads if self.reads else ''}",
                                      additional_headers={"x-lebot-key": os.environ.get("LEBOT_KEY", "")}, max_size=None) as ws:
            self.ws = ws
            if self.mode == "human":
                await ws.send("human")

            async def up():
                while True:
                    await asyncio.sleep(.04)
                    x = b"".join(self.buf.popleft() for _ in range(len(self.buf)))
                    if not x and time.monotonic() - (self.heard_at or 0) > .1:      # Discord sends nothing while nobody talks; the transcriber needs the silence
                        x = bytes(1280)
                    if x:
                        await ws.send(x)
            task, ear = asyncio.create_task(up()), None
            try:
                async for m in ws:
                    d = json.loads(m)
                    if d["type"] == "heard":
                        self.text = d["text"]
                    if d["type"] == "buzz" and self.wait:
                        ear = asyncio.create_task(self.called_on())
                    if d["type"] == "answer":
                        self.done = True
                    await self.on_event(d)
                if not self.done:
                    await self.on_event({"type": "Error", "error": "the server hung up"})
            finally:
                task.cancel()
                if ear:
                    ear.cancel()


def beep(hz, s=.22):
    t = np.arange(int(48000 * s)) / 48000
    x = np.sin(2 * np.pi * hz * t) * np.minimum(1, np.minimum(t, s - t) / .01) * 9000
    return np.repeat(x.astype(np.int16), 2).tobytes()


def spoken(answer):
    a = re.sub(r"\s*\(.*?\)", "", answer).strip()
    a = re.sub(r"\s*(?:<|→|->)\s*", ", then ", a)
    return a.replace("^", " to the ").replace("√", "root ") if len(a) > 1 else a + "."


INSIGHT_S = 14 * 60                # Discord lets a private message be edited for 15 minutes


def insight(tr, live=False):
    """one question as an embed: what it heard and what each model thought, when"""
    words, rows, prev = tr["text"].split(), [], {}
    for x in tr["rows"]:
        if x[0] == "buzz":
            rows.append(f"{x[1]:5.1f}s  >>> {x[2]}"); continue
        _, t, quick, a, p, n = x
        if quick in prev and prev[quick][0] == a.lower() and abs(prev[quick][1] - p) < .08:
            continue                                    # nothing new from this model
        prev[quick] = a.lower(), p
        rows.append(f"{t:5.1f}s {'turbo ' if quick == 'turbo' else 'fast  ' if quick else 'strong'} {round(p * 100):3}%  {a[:20]:20} | {' '.join(words[max(0, n - 2):n])[-16:]}")
    cut = len(rows) > 18
    table = "\n".join((["   ..."] if cut else []) + rows[-18:]).replace("`", "'")
    e = discord.Embed(title=f"{tr['title']}{' (live)' if live else ''}", color=0x7aa2f7 if live else 0x565f89)
    heard = discord.utils.escape_markdown(tr["text"])[-700:]
    why = "\n".join(f"`{t:.1f}s` {discord.utils.escape_markdown(' '.join(x.split()))[:260]} → **{discord.utils.escape_markdown(a)[:40]}**" for t, x, a in tr.get("thoughts", [])[-3:])
    e.description = f"**Heard**\n> {heard or '(nothing yet)'}\n{'**Reasoning** (strong model)' + chr(10) + why + chr(10) if why else ''}**Guesses** (time, model, how sure, answer | last words it had heard)\n```\n{table or 'nothing yet'}\n```\n" + "\n".join(tr["results"])
    return e


class Game:
    """Everything about one duel; at most one per server."""
    def __init__(self, vc, channel, reader, bonuses=False, strong=False, insights=False, confidence=None, fast=False):
        self.fast = fast
        self.seen, self.reads = [], []                  # first buzz of each tossup; how the reader behaved after LeBot's interrupts
        self.strong, self.confidence = strong, confidence
        log.info("game: reader %s, bonuses %s, strong %s, fast %s, insights %s, confidence %s", reader.display_name, bonuses, strong, fast, insights, confidence or "default")
        self.buzzed_at, self.reader_at = 0.0, -1e9
        GAMES.mkdir(parents=True, exist_ok=True)
        self.file = GAMES / time.strftime("%Y-%m-%d_%H%M%S.jsonl")
        self.rec("game", reader=reader.display_name, bonuses=bonuses, strong=strong, fast=fast, confidence=confidence)
        self.bonuses, self.bonus, self.undo, self.interrupt, self.reread = bonuses, None, None, False, False      # bonus: whose bonus is being read
        self.drafts, self.traces, self.marked, self.watchers = {}, [], None, {}       # traces: what insights shows, one per question read
        self.vc, self.channel, self.reader = vc, channel, reader
        self.loop, self.http = asyncio.get_running_loop(), httpx.AsyncClient(timeout=4)
        self.score, self.n, self.phase, self.q, self.task, self.msg, self.who = {"LeBot": 0, "Humans": 0}, 0, "idle", None, None, None, None
        self.active, self.lock, self.last = time.monotonic(), asyncio.Lock(), None
        c = vc._connection
        self.ears = Ears(lambda: bytes(vc.secret_key), lambda: c.ssrc_user_map, lambda: c.dave_session, lambda u, x: self.loop.call_soon_threadsafe(self.audio, u, x))
        c.add_socket_listener(self.ears.packet)
        self.panels = []                                # insights for everyone: [message, trace, what it shows now]
        self.public = asyncio.create_task(self.panel()) if insights else None

    def rec(self, kind, **d):
        """one line per event: wall clock, question number, what happened. A replay must never break a game, so a full disk is only logged."""
        try:
            with self.file.open("a") as f:
                f.write(json.dumps({"T": time.time(), "n": getattr(self, "n", 0), "kind": kind, **d}, default=str) + "\n")
        except OSError as e:
            log.warning("game file: %r", e)

    def audio(self, user, pcm):
        if user == self.reader.id:
            self.reader_at = time.monotonic()
        if user == self.reader.id and self.q:
            self.q.feed(pcm)

    def play(self, pcm):
        if self.vc.is_playing():
            self.vc.stop()
        self.vc.play(discord.PCMAudio(io.BytesIO(pcm)))

    async def voice(self, text):
        r = await self.http.post("https://api.deepgram.com/v1/speak?model=aura-2-zeus-en&encoding=linear16&sample_rate=48000&container=none",
                                 headers={"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}"}, json={"text": spoken(text)})
        r.raise_for_status()
        return np.repeat(np.frombuffer(r.content[:len(r.content) // 2 * 2], np.int16), 2).tobytes()

    def draft(self, text):
        """have the likely answer spoken already by the time LeBot is called on"""
        if text not in self.drafts:
            self.drafts[text] = asyncio.create_task(self.voice(text))
        return self.drafts[text]

    async def say(self, text):
        try:
            pcm = await self.draft(text)
            while self.vc.is_playing():
                await asyncio.sleep(.02)
            self.play(pcm)
        except Exception as e:
            log.warning("could not speak the answer: %r", e)

    def head(self):
        return f"**LeBot {self.score['LeBot']} – {self.score['Humans']} Humans**"

    async def show(self, body, view=None, new=False):
        text = f"{self.head()}\n{body}"[:1950]
        if new or not self.msg:
            self.msg = await self.channel.send(text, view=view, allowed_mentions=discord.AllowedMentions.none())
            if self.public and self.traces and not any(x[1] is self.traces[-1] for x in self.panels):
                self.panels.append([self.msg, self.traces[-1], None])
        else:
            await self.msg.edit(content=text, view=view)

    def bar(self):
        """in percent: fixed by the options, or whatever suits these opponents"""
        return self.confidence or round(best_bar(self.seen) * 100)

    def pace(self):
        """median of the reader's last eight, once there are three"""
        return tuple(float(x) for x in np.median(self.reads[-8:], 0)) if len(self.reads) >= 3 else None

    def listen(self, mode):
        self.quiet()
        if mode == "tossup":
            log.info("Q%d bar %d, reader %s, first buzzes %s", self.n, self.bar(), self.pace(), [w for _, w in self.seen[-20:]])
        self.q = q = Question(lambda d: self.event(q, d), mode, strong=self.strong, think=bool(self.public), gate=mode == "tossup" and not self.reread, bar=self.bar(), fast=self.fast, reads=self.pace())      # a reread may start anywhere
        if mode != "human":
            self.traces.append({"n": self.n, "title": f"Bonus {self.n}" if self.bonus else f"Question {self.n}" + " (reread)" * self.reread, "text": "", "rows": [], "results": [], "thoughts": [], "t": 0.0, "q": q})
        self.task = asyncio.create_task(self.guard(q))

    def quiet(self):
        """stop listening"""
        if self.task:
            self.task.cancel()
        self.q = self.task = None

    async def start(self, reread=False, note=""):
        if self.phase in ("reading", "closed"):
            return
        self.phase, self.who, self.active, self.reread, self.bonus = "reading", None, time.monotonic(), reread, None
        self.n += not reread
        self.drafts = {}
        self.listen("tossup")
        await self.show(f"{note}Question {self.n}: " + (f"listening. {self.reader.display_name}, reread it for LeBot." if reread else "talk freely. LeBot starts when it hears \"toss-up\" or \"physics, short answer\"."), Reading(self), new=True)

    async def start_bonus(self, side, note):
        self.phase, self.bonus, self.active, self.interrupt, self.last = "bot" if side == "LeBot" else "human", side, time.monotonic(), False, "(spoken)"
        self.listen("bonus" if side == "LeBot" else "human")
        await self.show(f"{note}Bonus for {side}: {self.reader.display_name}, read it all" + (". LeBot answers when you stop." if side == "LeBot" else ", then rule on their answer."), JudgeBonus(self), new=True)

    async def guard(self, q):
        self.loop.call_later(6, lambda: self.loop.create_task(self.deaf(q)))
        try:
            await q.run()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("question failed")
            await self.event(q, {"type": "Error", "error": type(e).__name__})

    def trace(self, q, d):
        """keep what insights shows"""
        tr = self.traces[-1] if self.traces else None
        if not tr or tr["q"] is not q:
            return
        tr["t"], k = d.get("t", tr["t"]), d["type"]
        if k == "heard" and not (q.done and self.phase == "human"):          # not the players' answers
            tr["text"] = d["text"]
        elif k == "thought":
            tr["thoughts"].append((tr["t"], d["text"], d["a"]))
        elif k == "check" and d.get("a"):
            tr["rows"].append(("check", tr["t"], "turbo" if d.get("fast") else bool(d["quick"]), d["a"], d.get("p") or 0, d.get("n", 0)))
        elif k == "buzz" and self.phase == "reading":
            tr["rows"].append(("buzz", tr["t"], f"LEBOT BUZZED: {WHY.get(d['why'], d['why'])}"))
        elif k == "answer":
            tr["rows"].append(("buzz", tr["t"], f"LEBOT ANSWERED: {d['guess']}"))

    def insights(self, user):
        """the last two questions this person may see. LeBot's thinking gives the answer away, so only the reader sees a question that is still being played"""
        open_ = lambda tr: tr["n"] == self.n and self.phase not in ("idle", "closed")
        seen = [tr for tr in self.traces if user == self.reader.id or not open_(tr)][-2:]
        return [insight(tr, open_(tr)) for tr in seen] or [discord.Embed(title="Insights", description="Nothing to show yet. " + ("Start a question." if user == self.reader.id else "Each question shows up here once it's over."))]

    async def panel(self):
        """insights on each question's own message, for everyone. Every 2.5 s: Discord allows about five edits in five seconds, and buzzes and rulings need some"""
        while True:
            for x in self.panels[-2:]:                  # the one before too: its ruling comes last
                msg, tr, old = x
                e = insight(tr, tr["n"] == self.n and self.phase not in ("idle", "closed"))
                if e.to_dict() != old:
                    try:
                        await msg.edit(embed=e); x[2] = e.to_dict()
                    except Exception as err:
                        log.warning("insights panel: %r", err)
            if self.phase == "closed":
                return
            await asyncio.sleep(2.5)

    async def watch(self, i):
        """keep one person's private insights message up to date"""
        old, end = None, time.monotonic() + INSIGHT_S
        try:
            while time.monotonic() < end:
                e = self.insights(i.user.id); new = [x.to_dict() for x in e]
                if new != old:
                    await i.edit_original_response(embeds=e); old = new
                if self.phase == "closed":
                    return
                await asyncio.sleep(1.5)
            await i.edit_original_response(content="Paused (Discord only allows 15 minutes). Press Insights again to go on.")
        except discord.HTTPException as e:              # the person dismissed it
            log.info("insights ended: %s", e)

    async def deaf(self, q):
        if self.q is q and q.mode != "human" and not q.heard_at and time.monotonic() - self.reader_at > 90:        # quiet between questions is fine
            s = self.vc._connection.dave_session
            log.warning("no reader audio: %s | encryption %s | speakers known %s, reader %s", dict(self.ears.n), s, self.ears.users(), self.reader.id)
            await self.channel.send(f"I can't hear {self.reader.display_name}. Check that you're unmuted in my voice channel, then talk again.")

    async def event(self, q, d):
        if q is not self.q:
            return
        k = d["type"]
        self.trace(q, d)
        self.rec("server", phase=self.phase, d=d)
        if k == "check":
            log.info("Q%d   %.1fs %s %s %s %s", self.n, d["t"], "turbo" if d.get("fast") else "quick" if d["quick"] else "slow", d.get("a"), d.get("p"), d.get("error", ""))
        elif k == "heard" and self.phase == "bot" and not self.bonus and not q.done:
            log.info("Q%d   after the buzz: %s", self.n, d["text"][q.at:])
            more = re.sub(r"\W", "", NOT_QUESTION.sub("", d["text"][q.at:]))
            if more != q.more and not q.go_at:
                q.more, q.read = more, time.time() - self.buzzed_at
        elif k != "heard" or not q.logged:
            q.logged = True
            log.info("Q%d %s | packets %s", self.n, d, dict(self.ears.n))
        if k == "heard" and q.gate and self.phase == "reading" and not getattr(q, "opened", False):
            q.opened = True
            asyncio.create_task(self.show(f"Question {self.n}: LeBot is listening.", Reading(self)))
        if k == "Error" and not q.done:
            self.phase, self.q = "idle", None
            await self.show(f"Something broke ({d['error'][:120]}). Press Next question and reread it.", Idle(self))
        elif k == "buzz" and self.phase == "reading":
            self.phase, self.who, self.interrupt, q.why, q.at = "bot", "LeBot", not d.get("finished"), WHY.get(d["why"], d["why"]), len(d["heard"])
            self.buzzed_at, q.beep_at, q.more, q.read, q.go_at = time.time(), time.monotonic(), "", 0.0, None
            self.play(beep(880))
            await self.show(f"🔔 **LeBot buzzed** ({q.why}). Say \"LeBot\" to call on it.\n> {d['heard']} **[buzz]**", Called(self))
        elif k == "draft" and self.phase == "bot" and d["guess"] != "UNKNOWN":
            self.draft(d["guess"])
        elif k == "answer" and self.phase == "bot":
            if not self.bonus and self.interrupt and q.go_at:
                self.reads.append((min(q.read, q.go_at - q.beep_at), q.go_at - q.beep_at + .6))
            self.last = a = "no answer" if d["guess"] == "UNKNOWN" else d["guess"]
            asyncio.create_task(self.say(a))
            text = q.text if self.bonus else f"{q.text[:q.at]} **[buzz]** {q.text[q.at:]}"
            await self.show(f"🔔 **LeBot: {discord.utils.escape_markdown(a)}** ({round(d['p'] * 100)}% sure{'' if self.bonus else ', ' + q.why}). Say \"correct\" or \"incorrect\".\n> {text}", (JudgeBonus if self.bonus else Judge)(self))
        elif k == "verdict" and self.phase in ("bot", "human"):
            asyncio.create_task(self.ruled(q, d["right"]))            # not from here: judge() stops the task this runs in

    async def ruled(self, q, right):
        async with self.lock:
            if q is self.q:
                await self.judge("right" if right else "neg" if self.interrupt else "wrong")

    async def buzz(self, i, user, typed=False):
        """a press of BUZZ, or "buzz" typed in the channel (i: the click or the message). Discord stamps it when it gets it; LeBot's own buzz has no such trip, so one stamped before LeBot's buzz wins even if it arrives after"""
        at, lost = discord.utils.snowflake_time(i.id).timestamp(), time.time() - self.buzzed_at
        early = self.phase == "bot" and not self.bonus and self.q and not self.q.done and at < self.buzzed_at
        self.rec("press", who=user.display_name, at=at, typed=typed, phase=self.phase, lebot_at=self.buzzed_at)
        log.info("Q%d BUZZ %s by %s: %.0f ms to get here, phase %s%s", self.n, "typed" if typed else "pressed", user.display_name, (time.time() - at) * 1000, self.phase, f", {(at - self.buzzed_at) * 1000:+.0f} ms from LeBot's" if self.phase == "bot" else "")
        if early:
            self.phase = "reading"
        if not await self.human(user):
            text = (f"LeBot was first, by {at - self.buzzed_at:.2f} s." if self.phase == "bot" and lost < 30 else f"{self.who.display_name} was first." if self.phase == "human" and self.who and not isinstance(self.who, str) else "Nothing to buzz on right now.")
            self.tell_later(i, text)

    def tell_later(self, i, text):
        async def send():
            try:
                if isinstance(i, discord.Message):
                    return await i.reply(text, mention_author=False)
                while not i.response.is_done():
                    await asyncio.sleep(.02)
                await i.followup.send(text, ephemeral=True)
            except discord.HTTPException as e:
                log.warning("could not tell them: %r", e)
        asyncio.create_task(send())

    async def human(self, user):
        if self.phase not in ("reading", "rebound"):
            return False
        q, late, self.phase, self.who, self.active, self.last = self.q, self.phase == "rebound", "human", user, time.monotonic(), "(spoken)"
        self.interrupt = not late and not (q and re.search(r"[.?]$", q.text) and time.monotonic() - (q.heard_at or 0) > .5)       # the reader had stopped: not an interrupt
        self.play(beep(440))
        self.rec("human", who=user.display_name, rebound=late, interrupt=self.interrupt, text=q.text if q else "")
        log.info("Q%d human buzz (%s)%s: %s", self.n, "rebound" if late else "first", " interrupt" if self.interrupt else "", q.text if q else "")
        if self.traces:
            self.traces[-1]["rows"].append(("buzz", self.traces[-1]["t"] if q else 0, f"{user.display_name} BUZZED"))
        if q and not late:
            await q.tell("human")
        else:
            self.listen("human")
        await self.show(f"🖐 **{user.display_name}** buzzed. Say your answer; the reader then says \"correct\" or \"incorrect\"." + (f"\n> {q.text} **[buzz]**" if q and q.text else ""), Judge(self))
        return True

    async def judge(self, kind):
        """kind: right | wrong | neg (wrong interrupt)"""
        if self.phase not in ("bot", "human"):
            return
        bot, late = self.phase == "bot", self.who is not None and self.reread
        me, other = ("LeBot", "Humans") if bot else ("Humans", "LeBot")
        self.undo = dict(score=dict(self.score), phase=self.phase, who=self.who, last=self.last, n=self.n, bonus=self.bonus, interrupt=self.interrupt, reread=self.reread, seen=list(self.seen))
        if not self.bonus and not self.reread:
            self.seen.append((self.bar() / 100, "LeBot" if bot else "right" if kind == "right" else "wrong"))
        worth, neg = 10 if self.bonus else 4, kind == "neg" and not self.bonus and not late            # the second team can't be penalised
        self.score[me] += worth * (kind == "right"); self.score[other] += 4 * neg
        name = me if self.bonus else "LeBot" if bot else self.who.display_name
        line = f"{'Bonus' if self.bonus else 'Q'}{'' if self.bonus else self.n}: {name} {discord.utils.escape_markdown(self.last)}: " + (f"right, +{worth}" if kind == "right" else f"wrong interrupt, +4 {other}" if neg else "wrong")
        done, was_bonus, first = kind == "right" or bool(self.bonus) or late, self.bonus, self.undo
        self.rec("ruling", ruling=kind, by=name, said=self.last, bonus=bool(self.bonus), score=dict(self.score))
        self.quiet(); self.phase = "idle"
        if self.traces:
            self.marked = self.traces[-1]; self.marked["results"].append(line)
        await self.show(line)
        if kind == "right" and self.bonuses and not was_bonus:
            return await self.start_bonus(me, "")
        if done:
            return await self.start()
        self.reread = True
        if bot:
            self.phase = "rebound"
            return await self.show("Humans may answer: reread it if LeBot interrupted. Press BUZZ, or move on.", Rebound(self), new=True)
        await self.start(reread=True)

    async def take_back(self):
        if not self.undo or self.phase not in ("reading", "rebound", "bot", "human", "idle"):
            return
        self.quiet()
        u, self.undo = self.undo, None
        self.__dict__.update(u)
        self.rec("took_back", score=dict(self.score))
        if self.marked:
            self.marked["results"].pop(); del self.traces[self.traces.index(self.marked) + 1:]; self.marked = None
        await self.show(f"Took back the last ruling. {'LeBot' if self.phase == 'bot' else 'Humans'} said {discord.utils.escape_markdown(self.last)}: how was it?", (JudgeBonus if self.bonus else Judge)(self), new=True)

    async def close(self, why="Bye."):
        self.quiet(); self.phase = "closed"
        self.vc._connection.remove_socket_listener(self.ears.packet)
        log.info("voice packets: %s", dict(self.ears.n))
        await self.vc.disconnect(force=True)
        await self.http.aclose()
        await self.channel.send(f"{self.head()}\n{why}")


def button(label, style, act, reader_only=True):
    class B(discord.ui.Button):
        async def callback(self, i):
            g = self.view.game
            if reader_only and i.user.id != g.reader.id:
                return await i.response.send_message("Only the reader can press that.", ephemeral=True)
            seen = asyncio.create_task(i.response.defer())          # not first: a buzz counts from the click
            async with g.lock:
                await act(g, i)
            await seen
    return B(label=label, style=style)


class Insights(discord.ui.Button):
    def __init__(self):
        super().__init__(label="Insights", style=discord.ButtonStyle.secondary)

    async def callback(self, i):
        g = self.view.game
        await i.response.send_message(embeds=g.insights(i.user.id), ephemeral=True)
        if i.user.id in g.watchers:
            g.watchers[i.user.id].cancel()
        g.watchers[i.user.id] = asyncio.create_task(g.watch(i))


def view(*buttons):
    def make(game):
        v = discord.ui.View(timeout=None)
        v.game = game
        for b in buttons:
            v.add_item(button(*b))
        v.add_item(Insights())
        return v
    return make


S = discord.ButtonStyle
NEXT = ("Next question", S.primary, lambda g, i: g.start())
BUZZ = ("BUZZ", S.success, lambda g, i: g.buzz(i, i.user), False)


async def cancel(g, i):
    if g.phase == "reading":
        g.quiet(); g.phase = "idle"
        if not g.reread:
            g.n -= 1
        if g.traces:
            g.traces.pop()
        await g.show("Paused: LeBot hears nothing. Press Resume when you're ready to read.", Paused(g))


async def open_up(g, i):
    if g.phase == "reading" and g.q:
        await g.q.tell("open")


async def go(g, i):
    if g.phase == "bot" and g.q:
        await g.q.tell("go")

UNDO = ("Undo last ruling", S.secondary, lambda g, i: g.take_back())
RULE = lambda label, style, kind: (label, style, lambda g, i: g.judge(kind))
Idle = view(NEXT, UNDO)
Paused = view(("Resume", S.primary, lambda g, i: g.start(reread=g.reread)), UNDO)
Reading = view(BUZZ, ("Pause", S.secondary, cancel), ("Question started", S.secondary, open_up), UNDO)
Called = view(("LeBot, go", S.primary, go))
Judge = view(RULE("Right +4", S.success, "right"), RULE("Wrong", S.secondary, "wrong"), RULE("Wrong interrupt", S.danger, "neg"))
JudgeBonus = view(RULE("Right +10", S.success, "right"), RULE("Wrong", S.secondary, "wrong"), UNDO)
Rebound = view(BUZZ, NEXT, UNDO)


def make_bot():
    intents = discord.Intents.default()
    intents.message_content = True                      # "buzz" typed in the game's channel is a buzz
    bot, games = discord.Bot(intents=intents), {}

    @bot.event
    async def on_message(m):
        g = m.guild and games.get(m.guild.id)
        if g and not m.author.bot and m.channel.id == g.channel.id and TYPED.fullmatch(m.content) and g.phase in ("reading", "rebound", "bot", "human"):
            async with g.lock:
                await g.buzz(m, m.author, typed=True)

    @bot.event
    async def on_ready():
        log.info("online as %s", bot.user)

    @bot.slash_command(guild_ids=[GUILD], description="LeBot joins your voice channel and plays while you read tossups")
    async def duel(ctx, bonuses: discord.Option(bool, "a 10 point bonus after each right tossup", required=False, default=False),
                   strong: discord.Option(bool, "for a top opponent: buzzes sooner, wrong a bit more often", required=False, default=False),
                   insights: discord.Option(bool, "for testing: everyone sees what LeBot hears and thinks, live", required=False, default=False),
                   confidence: discord.Option(int, "how sure before it buzzes, in percent. Leave empty: it adapts to who it plays. Lower is sooner", min_value=30, max_value=95, required=False, default=None),
                   crazy: discord.Option(bool, "for fun: buzzes on a hunch (strong, confidence 75)", required=False, default=False),
                   fast: discord.Option(bool, "Opus fast mode as a third opinion: buzzes a bit sooner, costs about 10 cents more a question", required=False, default=False)):
        v = ctx.author.voice
        if not v or not v.channel:
            return await ctx.respond("Join a voice channel first, then run /duel.", ephemeral=True)
        if ctx.guild.id in games:
            return await ctx.respond("A game is already on. Use /stop first.", ephemeral=True)
        games[ctx.guild.id] = None                      # taken while connecting
        await ctx.defer()
        try:
            vc = await v.channel.connect(timeout=20)
            g = games[ctx.guild.id] = Game(vc, ctx.channel, ctx.author, bonuses, strong or crazy, insights, 75 if crazy else confidence, fast)
        except Exception as e:
            games.pop(ctx.guild.id, None)
            log.exception("could not join")
            return await ctx.respond(f"I couldn't join the voice channel ({type(e).__name__}).")
        await ctx.respond(f"I'm in. {ctx.author.display_name} reads. Everyone else buzzes with the BUZZ button, or by sending \"buzz\" (or just \"b\") in this channel."
                          + "\nPress Next question, then read. When you hear my beep, finish the word you're on and say \"LeBot\"; it answers after that. Then say \"correct\" or \"incorrect\" and it keeps score and moves on by itself (or use the buttons). Insights shows you, privately, what LeBot hears and thinks: live for the reader, after each question for everyone else." + " This game shows it to everyone, live." * insights + " I only listen to the reader, and the reader's voice goes to Deepgram to be transcribed.")
        await g.show("Ready.", Idle(g), new=True)

    @bot.slash_command(guild_ids=[GUILD], description="Stop the game and leave")
    async def stop(ctx):
        g = games.pop(ctx.guild.id, None)
        await ctx.respond("Stopped." if g else "No game is on.", ephemeral=not g)
        if g:
            await g.close()

    async def sweep():
        while True:
            await asyncio.sleep(30)
            for k, g in list(games.items()):
                if g and (not g.vc.is_connected() or g.reader.id not in g.vc.channel.voice_states or time.monotonic() - g.active > QUIET_LEAVE_S):
                    games.pop(k, None)
                    try:
                        await g.close("The reader left or nothing happened for a while, so I'm leaving.")
                    except Exception:
                        log.exception("closing")

    @bot.listen("on_connect")
    async def once():
        if not hasattr(bot, "sweeper"):
            bot.sweeper = asyncio.create_task(sweep())
    return bot


async def check(wav):
    """a recording as Discord packets (Opus, header extension, transport encryption; no end-to-end layer) -> Ears -> /play"""
    import subprocess
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", wav, "-f", "s16le", "-ar", "48000", "-ac", "2", "-"], capture_output=True, check=True).stdout
    key, enc, out = os.urandom(32), discord.opus.Encoder(), []
    t0 = time.monotonic()

    async def event(d):
        if d["type"] != "check" or os.environ.get("CHECKS"):
            out.append(d); print(f"{time.monotonic() - t0:5.2f}", {k: v for k, v in d.items() if k != "type"} if d["type"] != "heard" else d["text"][-70:])
    q = Question(event, *sys.argv[3:4], wait=len(sys.argv) > 3)
    e = Ears(lambda: key, lambda: {7: 42}, lambda: None, lambda u, x: q.feed(x) if u == 42 else None)
    run = asyncio.create_task(q.run())
    for i in range(0, len(pcm) - 3839, 3840):
        await asyncio.sleep(max(0, i / 192000 - (time.monotonic() - t0)))
        head, n = struct.pack(">BBHII", 0x90, 120, i // 3840 & 65535, i // 4, 7) + b"\xbe\xde\x00\x01", struct.pack(">I", i // 3840)
        body = nacl.secret.Aead(key).encrypt(b"\x10\xff\x00\x00" + enc.encode(pcm[i:i + 3840], 960), head, n + bytes(20)).ciphertext
        e.packet(head + body + n)
        if run.done():
            break
    q.heard_at = None
    await asyncio.wait_for(run, 30)
    print(dict(e.n))
    assert e.n["heard"] > 50 and out[-1]["type"] in ("answer", "verdict")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if not discord.opus.is_loaded():
        try:
            discord.opus.load_opus("libopus.so.0")
        except OSError:
            pass
    asyncio.run(check(sys.argv[2])) if sys.argv[1:2] == ["check"] else make_bot().run(os.environ["DISCORD_TOKEN"])
