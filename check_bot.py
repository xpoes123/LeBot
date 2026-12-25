"""Scoring and buzz order of the Discord game, with a fake call.   <bot venv>/python check_bot.py"""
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
who = lambda i, n: types.SimpleNamespace(id=i, display_name=n, bot=False)

async def main():
    async def hang(self): await asyncio.sleep(99)
    bot.Question.run = hang
    async def quiet(self, a): pass
    bot.Game.say = quiet
    g = bot.Game(VC(), CH(), who(1, "Reader"), who(2, "Player"))
    async def ev(**d):
        await g.event(g.q, d); await asyncio.sleep(.01)
    loud = (np.ones(320) * 3000).astype(np.int16).tobytes()
    # LeBot buzzes; a late human buzz does nothing; "correct" scores and opens the next question
    await g.start(); g.q.text = "what is"; await ev(type="buzz", why="sure", heard="what", finished=False); assert not await g.human(who(2, "Player"))
    await ev(type="answer", guess="Water", p=.97); await ev(type="verdict", right=True); assert g.score == {"LeBot": 4, "Humans": 0} and g.phase == "reading" and g.n == 2
    await g.judge("right"); assert g.score["LeBot"] == 4
    # wrong interrupt: +4 to the humans, one of them takes the rebound; then on to question 3
    await ev(type="buzz", why="early", heard="x", finished=False); await ev(type="answer", guess="UNKNOWN", p=0); await ev(type="verdict", right=False); assert g.score["Humans"] == 4 and g.phase == "rebound"
    assert await g.human(who(3, "Other")); assert g.q.mode == "human"; await ev(type="verdict", right=True); assert g.score["Humans"] == 8 and g.phase == "reading" and g.n == 3
    # wrong after the end is no penalty; undo brings the choice back
    await ev(type="buzz", why="question mark", heard="x?", finished=True); await ev(type="answer", guess="7", p=.2); await ev(type="verdict", right=False); assert g.score["Humans"] == 8 and g.phase == "rebound"
    await g.take_back(); assert g.phase == "bot"; await g.judge("right"); assert g.score == {"LeBot": 8, "Humans": 8} and g.n == 4
    # the named player buzzes by talking; the reader and strangers don't; a wrong interrupt gives LeBot 4 and a reread, where LeBot can't be penalised
    q = g.q
    for _ in range(20): g.audio(1, loud); g.audio(3, loud)
    await asyncio.sleep(.01); assert g.phase == "reading" and q.buf
    for _ in range(9): g.audio(2, loud)
    await asyncio.sleep(.01); assert g.phase == "human" and q.mode == "human"; await ev(type="buzz", why="sure", heard="x"); assert g.phase == "human"
    await ev(type="verdict", right=False); assert g.score == {"LeBot": 12, "Humans": 8} and g.phase == "reading" and g.reread and g.n == 4, (g.score, g.phase, g.n)
    await ev(type="buzz", why="sure", heard="x", finished=False); await ev(type="answer", guess="7", p=.2); await ev(type="verdict", right=False); assert g.score == {"LeBot": 12, "Humans": 8} and g.n == 5 and g.phase == "reading"
    await ev(type="Error", error="x"); assert g.phase == "idle"
    # after LeBot's miss the player may take it by talking; with everyone=True so may anybody but the reader
    g.phase = "idle"; g.reread = False; await g.start(); await ev(type="buzz", why="sure", heard="x", finished=True); await ev(type="answer", guess="7", p=.2); await ev(type="verdict", right=False); assert g.phase == "rebound"
    for _ in range(9): g.audio(3, loud)
    await asyncio.sleep(.01); assert g.phase == "rebound"
    for _ in range(9): g.audio(2, loud)
    await asyncio.sleep(.01); assert g.phase == "human"; await ev(type="verdict", right=False); assert g.phase == "reading"
    g.everyone = True; g.vc.guild = types.SimpleNamespace(get_member=lambda i: types.SimpleNamespace(id=i, display_name="Third", bot=i == 9))
    for _ in range(9): g.audio(1, loud); g.audio(9, loud)
    await asyncio.sleep(.01); assert g.phase == "reading"
    for _ in range(9): g.audio(3, loud)
    await asyncio.sleep(.01); assert g.phase == "human" and g.who.display_name == "Third"; await ev(type="verdict", right=True); g.score["Humans"] = 8; g.score["LeBot"] = 12; g.everyone = False; g.phase = "idle"; g.reread = False
    # bonuses go to whoever got the tossup, once
    g.bonuses = True
    await g.start(); await ev(type="buzz", why="sure", heard="x", finished=True); await ev(type="answer", guess="7", p=.9); await ev(type="verdict", right=True); assert g.bonus == "LeBot" and g.q.mode == "bonus"
    await ev(type="answer", guess="8", p=.9); await ev(type="verdict", right=True); assert g.score["LeBot"] == 26 and g.phase == "reading" and not g.bonus
    await g.human(who(2, "Player")); await ev(type="verdict", right=True); assert g.bonus == "Humans" and g.q.mode == "human"; await ev(type="verdict", right=False); assert g.score["Humans"] == 12 and g.phase == "reading"
    await g.close(); assert bot.spoken("6√6 (six)") == "6root 6" and bot.spoken("Y") == "Y." and bot.spoken("A–B (90°) < C–C (120°)") == "A–B, then C–C"
    print("game ok")
asyncio.run(main())
