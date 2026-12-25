"""Scoring and buzz order of the Discord game, with a fake call.   <bot venv>/python test_bot.py"""
import asyncio, types
import numpy as np
import bot

class VC:
    secret_key = bytes(32); playing = False
    def __init__(s): s._connection = types.SimpleNamespace(ssrc_user_map={}, dave_session=None, add_socket_listener=lambda f: 0, remove_socket_listener=lambda f: 0)
    def is_playing(s): return False
    def play(s, x): pass
    async def disconnect(s, force): pass
class Msg:
    async def edit(s, content, view): CH.said.append(content)
class CH:
    said = []
    async def send(s, text, **k): CH.said.append(text); return Msg()
who = lambda i, n: types.SimpleNamespace(id=i, display_name=n)

async def main():
    async def hang(self): await asyncio.sleep(99)
    bot.Question.run = hang
    async def quiet(self, a): pass
    bot.Game.say = quiet
    g = bot.Game(VC(), CH(), who(1, "Reader"), who(2, "Player"))
    ev = lambda **d: g.event(g.q, d)
    # LeBot buzzes; a late human buzz does nothing; right answer scores
    await g.start(); g.q.text = "what is"; await ev(type="buzz", why="sure", heard="what"); assert not await g.human(who(2, "Player"))
    await ev(type="answer", guess="Water", p=.97); await g.judge("right"); await g.judge("right"); assert g.score == {"LeBot": 4, "Humans": 0}, g.score
    # LeBot wrong interrupt, human takes the rebound
    await g.start(); await ev(type="buzz", why="early", heard="x"); await ev(type="answer", guess="UNKNOWN", p=0); await g.judge("neg"); assert g.score["Humans"] == 4 and g.phase == "rebound"
    assert await g.human(who(3, "Other")); await g.judge("right"); assert g.score["Humans"] == 8 and g.phase == "idle"
    # the named player buzzes by talking; the reader and strangers don't; LeBot's late messages are ignored
    await g.start(); q = g.q; loud = (np.ones(320) * 3000).astype(np.int16).tobytes()
    for _ in range(20): g.audio(1, loud); g.audio(3, loud)
    await asyncio.sleep(.01); assert g.phase == "reading" and q.buf
    for _ in range(9): g.audio(2, loud)
    await asyncio.sleep(.01); assert g.phase == "human"; await g.event(q, dict(type="buzz", why="sure", heard="x")); assert g.phase == "human"
    await g.judge("neg"); assert g.score == {"LeBot": 8, "Humans": 8}
    await g.start(); await ev(type="Error", error="x"); assert g.phase == "idle"
    await g.close(); assert bot.spoken("6√6 (six)") == "6root 6" and bot.spoken("Y") == "Y."
    print("game ok")
asyncio.run(main())
