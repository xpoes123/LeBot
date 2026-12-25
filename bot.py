"""LeBot in a Discord call: it listens to the reader, buzzes with a sound, says its answer, and keeps score. Tossups only.
  /duel [player]    you read; LeBot joins your voice channel. Humans buzz with the button (or the named player just starts talking)
  /stop             leave
All the thinking is the server's /play (player.py). This only moves audio and buttons.
Env (.env): DISCORD_TOKEN, LEBOT_KEY, LEBOT_URL, DEEPGRAM_API_KEY (spoken answers; without it the answer is text only).
  python bot.py            python bot.py check clip.wav   (no Discord: encrypts a recording like Discord does, runs it through the receiver and /play)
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
from urllib.parse import quote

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
WHY = {"sure": "sure of the answer", "early": "expects to have it in time", "last item": "last item started", "heard choice": "heard its choice", "choice Z": "choice Z started",
       "question mark": "question over", "pause": "reader stopped"}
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


class Question:
    """One tossup: reader audio in, on_event(message) out for every message of /play."""
    def __init__(self, on_event):
        self.buf, self.heard_at, self.on_event, self.text, self.done, self.logged = collections.deque(), None, on_event, "", False, False

    def feed(self, pcm):
        self.buf.append(pcm); self.heard_at = time.monotonic()

    async def run(self):
        async with websockets.connect(f"ws{URL[4:]}/play?pcm=1&window={WINDOW}&key={quote(os.environ.get('LEBOT_KEY', ''))}", max_size=None) as ws:
            async def up():
                while True:
                    await asyncio.sleep(.04)
                    x = b"".join(self.buf.popleft() for _ in range(len(self.buf)))
                    if not x and time.monotonic() - (self.heard_at or 0) > .1:      # Discord sends nothing while nobody talks; the transcriber needs the silence
                        x = bytes(1280)
                    if x:
                        await ws.send(x)
            task = asyncio.create_task(up())
            try:
                async for m in ws:
                    d = json.loads(m)
                    if d["type"] == "heard":
                        self.text = d["text"]
                    if d["type"] == "answer":
                        self.done = True
                    await self.on_event(d)
                    if self.done:
                        return
                if not self.done:
                    await self.on_event({"type": "Error", "error": "the server hung up"})
            finally:
                task.cancel()


def beep(hz, s=.22):
    t = np.arange(int(48000 * s)) / 48000
    x = np.sin(2 * np.pi * hz * t) * np.minimum(1, np.minimum(t, s - t) / .01) * 9000
    return np.repeat(x.astype(np.int16), 2).tobytes()


def spoken(answer):
    a = re.sub(r"\s*\(.*?\)", "", answer).strip()
    return a.replace("^", " to the ").replace("√", "root ") if len(a) > 1 else a + "."


class Game:
    """Everything about one duel; at most one per server."""
    def __init__(self, vc, channel, reader, player):
        self.vc, self.channel, self.reader, self.player = vc, channel, reader, player
        self.loop, self.http = asyncio.get_running_loop(), httpx.AsyncClient(timeout=4)
        self.score, self.n, self.phase, self.q, self.task, self.msg, self.who, self.loud = {"LeBot": 0, "Humans": 0}, 0, "idle", None, None, None, None, 0
        self.active, self.lock, self.last = time.monotonic(), asyncio.Lock(), None
        c = vc._connection
        self.ears = Ears(lambda: bytes(vc.secret_key), lambda: c.ssrc_user_map, lambda: c.dave_session, lambda u, x: self.loop.call_soon_threadsafe(self.audio, u, x))
        c.add_socket_listener(self.ears.packet)

    def audio(self, user, pcm):
        if user == self.reader.id and self.q:
            self.q.feed(pcm)
        elif self.phase == "reading" and self.player and user == self.player.id:       # the named player talks: that is a buzz
            x = np.frombuffer(pcm, np.int16).astype(float)
            self.loud = self.loud + 1 if np.sqrt((x * x).mean()) > 500 else 0
            if self.loud >= 8:                                                          # 160 ms, so a click or a breath doesn't count
                self.loop.create_task(self.human(self.player))

    def play(self, pcm):
        if self.vc.is_playing():
            self.vc.stop()
        self.vc.play(discord.PCMAudio(io.BytesIO(pcm)))

    async def say(self, text):
        try:
            r = await self.http.post("https://api.deepgram.com/v1/speak?model=aura-2-thalia-en&encoding=linear16&sample_rate=48000&container=none",
                                     headers={"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}"}, json={"text": spoken(text)})
            r.raise_for_status()
            while self.vc.is_playing():
                await asyncio.sleep(.02)
            self.play(np.repeat(np.frombuffer(r.content[:len(r.content) // 2 * 2], np.int16), 2).tobytes())
        except Exception as e:
            log.warning("could not speak the answer: %r", e)

    def head(self):
        return f"**LeBot {self.score['LeBot']} – {self.score['Humans']} Humans**"

    async def show(self, body, view=None, new=False):
        text = f"{self.head()}\n{body}"[:1950]
        if new or not self.msg:
            self.msg = await self.channel.send(text, view=view, allowed_mentions=discord.AllowedMentions.none())
        else:
            await self.msg.edit(content=text, view=view)

    async def start(self):
        if self.phase == "reading":
            return
        self.phase, self.who, self.loud, self.active, self.n = "reading", None, 0, time.monotonic(), self.n + 1
        self.q = q = Question(lambda d: self.event(q, d))
        self.task = asyncio.create_task(self.guard(q))
        await self.show(f"Question {self.n}: listening. {self.reader.display_name}, read now.", Reading(self), new=True)

    async def guard(self, q):
        self.loop.call_later(6, lambda: self.loop.create_task(self.deaf(q)))
        try:
            await q.run()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("question failed")
            await self.event(q, {"type": "Error", "error": type(e).__name__})

    async def deaf(self, q):
        if self.q is q and self.phase == "reading" and not q.heard_at:
            s = self.vc._connection.dave_session
            log.warning("no reader audio: %s | encryption %s | speakers known %s, reader %s", dict(self.ears.n), s, self.ears.users(), self.reader.id)
            await self.show(f"I can't hear {self.reader.display_name}. Check that you're unmuted in my voice channel, then talk again.", Reading(self))

    async def event(self, q, d):
        if q is not self.q:
            return
        if d["type"] in ("buzz", "answer", "Error") or d["type"] == "heard" and not q.logged:
            q.logged = True
            log.info("Q%d %s | packets %s", self.n, {k: v for k, v in d.items() if k != "heard"}, dict(self.ears.n))
        if d["type"] == "Error":
            self.phase, self.q = "idle", None
            await self.show(f"Something broke ({d['error'][:120]}). Press Next question and reread it.", Idle(self))
        elif d["type"] == "buzz" and self.phase == "reading":
            self.phase, self.who, q.why = "bot", "LeBot", WHY.get(d["why"], d["why"])
            self.play(beep(880))
            q.at = len(d["heard"])
        elif d["type"] == "answer" and self.phase == "bot":
            a = "no answer" if d["guess"] == "UNKNOWN" else d["guess"]
            self.last, self.q = a, None
            asyncio.create_task(self.say(a))
            t = q.text
            await self.show(f"🔔 **LeBot: {discord.utils.escape_markdown(a)}** ({round(d['p'] * 100)}% sure, {q.why})\n> {t[:q.at]} **[buzz]** {t[q.at:]}", Judge(self))

    async def human(self, user):
        if self.phase not in ("reading", "rebound"):
            return False
        q, late, self.phase, self.who, self.active = self.q, self.phase == "rebound", "human", user, time.monotonic()
        self.q = None
        if self.task and not late:
            self.task.cancel()
        self.play(beep(440))
        self.last = "(spoken)"
        await self.show(f"🖐 **{user.display_name}** buzzed. Say your answer." + (f"\n> {q.text} **[buzz]**" if q and q.text else ""), Judge(self))
        return True

    async def judge(self, kind):
        """kind: right | wrong | neg (wrong interrupt)"""
        if self.phase not in ("bot", "human"):
            return
        me, other = ("LeBot", "Humans") if self.phase == "bot" else ("Humans", "LeBot")
        self.score[me] += 4 * (kind == "right"); self.score[other] += 4 * (kind == "neg")
        bot, name = self.phase == "bot", self.who if self.phase == "bot" else self.who.display_name
        line = f"Q{self.n}: {name} {discord.utils.escape_markdown(self.last)}: " + {"right": "right, +4", "wrong": "wrong", "neg": f"wrong interrupt, +4 {other}"}[kind]
        if kind != "right" and bot:
            self.phase = "rebound"
            return await self.show(line + "\nHumans may answer: buzz, or move on.", Rebound(self))
        self.phase = "idle"
        await self.show(line + ("\nReread it for LeBot with Next question, or move on." if kind != "right" else ""), Idle(self))

    async def close(self, why="Bye."):
        self.phase, self.q = "closed", None
        if self.task:
            self.task.cancel()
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
            if not reader_only and i.user.id == g.reader.id and g.player:
                return await i.response.send_message("You're reading, so you can't buzz.", ephemeral=True)
            await i.response.defer()
            async with g.lock:
                await act(g, i)
    return B(label=label, style=style)


def view(*buttons):
    def make(game):
        v = discord.ui.View(timeout=None)
        v.game = game
        for b in buttons:
            v.add_item(button(*b))
        return v
    return make


S = discord.ButtonStyle
NEXT = ("Next question", S.primary, lambda g, i: g.start())
BUZZ = ("BUZZ", S.success, lambda g, i: g.human(i.user), False)


async def cancel(g, i):
    if g.phase == "reading":
        g.task.cancel(); g.phase, g.q = "idle", None
        await g.show(f"Question {g.n} cancelled.", Idle(g))

Idle = view(NEXT)
Reading = view(BUZZ, ("Cancel", S.secondary, cancel))
Judge = view(("Right +4", S.success, lambda g, i: g.judge("right")), ("Wrong", S.secondary, lambda g, i: g.judge("wrong")), ("Wrong interrupt", S.danger, lambda g, i: g.judge("neg")))
Rebound = view(BUZZ, NEXT)


def make_bot():
    intents = discord.Intents.default()
    bot, games = discord.Bot(intents=intents), {}

    @bot.event
    async def on_ready():
        log.info("online as %s", bot.user)

    @bot.slash_command(guild_ids=[GUILD], description="LeBot joins your voice channel and plays while you read tossups")
    async def duel(ctx, player: discord.Option(discord.Member, "who plays LeBot: they can buzz by just talking", required=False)):
        v = ctx.author.voice
        if not v or not v.channel:
            return await ctx.respond("Join a voice channel first, then run /duel.", ephemeral=True)
        if ctx.guild.id in games:
            return await ctx.respond("A game is already on. Use /stop first.", ephemeral=True)
        games[ctx.guild.id] = None                      # taken while connecting
        await ctx.defer()
        try:
            vc = await v.channel.connect(timeout=20)
            g = games[ctx.guild.id] = Game(vc, ctx.channel, ctx.author, player)
        except Exception as e:
            games.pop(ctx.guild.id, None)
            log.exception("could not join")
            return await ctx.respond(f"I couldn't join the voice channel ({type(e).__name__}).")
        await ctx.respond(f"I'm in. {ctx.author.display_name} reads" + (f", {player.display_name} plays (talk to buzz, or press BUZZ)." if player else ". Anyone can press BUZZ.")
                          + "\nPress Next question, then read. When you hear my beep, finish the word you're on. I only listen to the reader, and the reader's voice goes to Deepgram to be transcribed.")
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
        if d["type"] != "check":
            out.append(d); print(f"{time.monotonic() - t0:5.2f}", {k: v for k, v in d.items() if k != "type"} if d["type"] != "heard" else d["text"][-70:])
    q = Question(event)
    e = Ears(lambda: key, lambda: {7: 42}, lambda: None, lambda u, x: q.feed(x) if u == 42 else None)
    run = asyncio.create_task(q.run())
    for i in range(0, len(pcm) - 3839, 3840):
        await asyncio.sleep(max(0, i / 192000 - (time.monotonic() - t0)))
        head, n = struct.pack(">BBHII", 0x90, 120, i // 3840 & 65535, i // 4, 7) + b"\xbe\xde\x00\x01", struct.pack(">I", i // 3840)
        body = nacl.secret.Aead(key).encrypt(b"\x10\xff\x00\x00" + enc.encode(pcm[i:i + 3840], 960), head, n + bytes(20)).ciphertext
        e.packet(head + body + n)
        if run.done():
            break
    await asyncio.wait_for(run, 15)
    print(dict(e.n))
    assert e.n["heard"] > 50 and out[-1]["type"] == "answer"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if not discord.opus.is_loaded():
        try:
            discord.opus.load_opus("libopus.so.0")
        except OSError:
            pass
    asyncio.run(check(sys.argv[2])) if sys.argv[1:2] == ["check"] else make_bot().run(os.environ["DISCORD_TOKEN"])
