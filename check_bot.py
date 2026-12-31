"""Scoring and buzz order of the Discord game, with a fake call.   <bot venv>/python check_bot.py"""
import asyncio, json, shutil, tempfile, types
from pathlib import Path
import numpy as np
import bot

class VC:
    secret_key = bytes(32); playing = False
    def __init__(s): s._connection = types.SimpleNamespace(ssrc_user_map={}, dave_session=None, add_socket_listener=lambda f: 0, remove_socket_listener=lambda f: 0)
    def is_playing(s): return False
    def play(s, x): pass
    async def disconnect(s, force): pass
class Msg:
    async def edit(s, content=None, view=None, embed=None): CH.said.append(content or embed)
class CH:
    said = []
    async def send(s, text, **k): CH.said.append(text); return Msg()
who = lambda i, n: types.SimpleNamespace(id=i, display_name=n, bot=False)

async def main():
    async def hang(self): await asyncio.sleep(99)
    bot.Question.run = hang
    async def quiet(self, a): pass
    bot.Game.say = quiet
    bot.GAMES = Path(tempfile.mkdtemp())
    g = bot.Game(VC(), CH(), who(1, "Reader")); first_file = g.file
    async def ev(**d):
        await g.event(g.q, d); await asyncio.sleep(.01)
    loud = (np.ones(320) * 3000).astype(np.int16).tobytes()
    # LeBot buzzes; a late human buzz does nothing; "correct" scores and opens the next question
    await g.start(); g.q.text = "what is"; await ev(type="buzz", why="sure", heard="what", finished=False); assert not await g.human(who(2, "Player"))
    await ev(type="answer", guess="Water", p=.97); await ev(type="verdict", right=True); assert g.score == {"LeBot": 4, "Humans": 0} and g.phase == "reading" and g.n == 2
    kinds = [json.loads(l) for l in first_file.read_text().splitlines()]         # the game file has what a replay needs
    assert [k["kind"] for k in kinds] == ["game", "server", "server", "server", "ruling"] and kinds[-1]["score"] == {"LeBot": 4, "Humans": 0} and kinds[2]["d"]["guess"] == "Water", kinds
    await g.judge("right"); assert g.score["LeBot"] == 4
    # wrong interrupt: +4 to the humans, one of them takes the rebound; then on to question 3
    await ev(type="buzz", why="early", heard="x", finished=False); await ev(type="answer", guess="UNKNOWN", p=0); await ev(type="verdict", right=False); assert g.score["Humans"] == 4 and g.phase == "rebound"
    assert await g.human(who(3, "Other")); assert g.q.mode == "human"; await ev(type="verdict", right=True); assert g.score["Humans"] == 8 and g.phase == "reading" and g.n == 3
    # wrong after the end is no penalty; undo brings the choice back
    await ev(type="buzz", why="question mark", heard="x?", finished=True); await ev(type="answer", guess="7", p=.2); await ev(type="verdict", right=False); assert g.score["Humans"] == 8 and g.phase == "rebound"
    await g.take_back(); assert g.phase == "bot"; await g.judge("right"); assert g.score == {"LeBot": 8, "Humans": 8} and g.n == 4
    # talking is never a buzz, the button is; a wrong interrupt gives LeBot 4 and a reread, where LeBot can't be penalised
    q = g.q
    for _ in range(20): g.audio(1, loud); g.audio(3, loud); g.audio(2, loud)
    await asyncio.sleep(.01); assert g.phase == "reading" and q.buf
    first = await asyncio.gather(g.human(who(2, "Player")), g.human(who(3, "Other"))); assert first == [True, False]
    await asyncio.sleep(.01); assert g.phase == "human" and q.mode == "human"; await ev(type="buzz", why="sure", heard="x"); assert g.phase == "human"
    await ev(type="verdict", right=False); assert g.score == {"LeBot": 12, "Humans": 8} and g.phase == "reading" and g.reread and g.n == 4, (g.score, g.phase, g.n)
    await ev(type="buzz", why="sure", heard="x", finished=False); await ev(type="answer", guess="7", p=.2); await ev(type="verdict", right=False); assert g.score == {"LeBot": 12, "Humans": 8} and g.n == 5 and g.phase == "reading"
    await ev(type="Error", error="x"); assert g.phase == "idle"
    g.phase = "idle"; g.reread = False
    # bonuses go to whoever got the tossup, once
    g.bonuses = True
    await g.start(); await ev(type="buzz", why="sure", heard="x", finished=True); await ev(type="answer", guess="7", p=.9); await ev(type="verdict", right=True); assert g.bonus == "LeBot" and g.q.mode == "bonus"
    await ev(type="answer", guess="8", p=.9); await ev(type="verdict", right=True); assert g.score["LeBot"] == 26 and g.phase == "reading" and not g.bonus
    await g.human(who(2, "Player")); await ev(type="verdict", right=True); assert g.bonus == "Humans" and g.q.mode == "human"; await ev(type="verdict", right=False); assert g.score["Humans"] == 12 and g.phase == "reading"
    # insights: live for the reader, only finished questions for players; undo takes the ruling off again
    g.bonuses = False; n = g.n; await ev(type="heard", t=2, text="Physics short answer what is the `speed`"); await ev(type="check", t=2.5, quick=False, a="Light", p=.9, n=5)
    await ev(type="check", t=3, quick=False, a="light", p=.92, n=6); txt = lambda u: " ".join(e.title + e.description for e in g.insights(u))
    assert "Light" in txt(1) and "(live)" in txt(1) and "Light" not in txt(2) and f"Question {n}" not in txt(2)
    await ev(type="buzz", why="steady", heard="Physics", finished=False, t=3.2); await ev(type="answer", guess="Light", p=.9, t=5); assert "Light" not in txt(2)
    await ev(type="verdict", right=False); assert g.phase == "rebound" and "Light" not in txt(2)
    await g.human(who(2, "Player")); await ev(type="verdict", right=True); assert g.n == n + 1 and "LEBOT BUZZED" in txt(2) and "Player BUZZED" in txt(2) and txt(2).count("strong") == 1, txt(2)
    await g.take_back(); assert "Light" not in txt(2) and g.traces[-1]["n"] == n; await g.judge("right"); assert "Light" in txt(2)
    g.traces[-2]["rows"] = [("check", i, i % 2 == 0, f"answer {i} " * 9, .5, 9) for i in range(90)]; g.traces[-2]["text"] = "*word* " * 900; g.traces[-2]["thoughts"] = [(1, "*word* " * 90, "a_b" * 90)] * 5; g.traces[-1] = {**g.traces[-2], "n": g.n}; assert all(len(e) < 3000 or len(e.description) < 4096 for e in g.insights(1)) and sum(map(len, g.insights(1))) < 6000
    sent = []
    class I:
        user = who(2, "Player")
        class response:
            async def send_message(**k): sent.append(k)
        async def edit_original_response(self, **k): sent.append(k)
    b = [x for x in bot.Reading(g).children if isinstance(x, bot.Insights)][0]; await b.callback(I()); await asyncio.sleep(.05); assert len(sent) == 2 and sent[0]["ephemeral"] and sent[1]["embeds"]
    assert hasattr(bot.discord.Interaction, "edit_original_response")
    await g.close(); g.watchers[2].cancel(); assert bot.spoken("6√6 (six)") == "6root 6" and bot.spoken("Y") == "Y." and bot.spoken("A–B (90°) < C–C (120°)") == "A–B, then C–C"
    # pause keeps the question number; a reread is never held back until an opening is heard
    g = bot.Game(VC(), CH(), who(1, "Reader")); i = types.SimpleNamespace(user=who(1, "Reader")); await g.start(); assert g.q.gate; await bot.cancel(g, i); assert g.q is None and g.phase == "idle" and g.n == 0
    g.audio(1, loud); await g.start(reread=g.reread); assert g.n == 1 and g.q.gate; await ev(type="heard", t=1, text="Physics"); assert "LeBot is listening" in CH.said[-1]
    await g.human(who(2, "Player")); await ev(type="verdict", right=False); assert g.reread and not g.q.gate; await bot.cancel(g, i); await g.start(reread=g.reread); assert g.n == 1 and g.reread and not g.q.gate; await g.close()
    # a click stamped before LeBot's buzz wins though it arrives later; one stamped after is told who was first
    import time
    told = []
    def press(user, at):
        async def send(t, **k): told.append(t)
        return types.SimpleNamespace(id=int((at * 1000 - 1420070400000)) << 22, user=user, response=types.SimpleNamespace(is_done=lambda: True), followup=types.SimpleNamespace(send=send))
    g = bot.Game(VC(), CH(), who(1, "Reader")); await g.start(); await ev(type="buzz", why="sure", heard="x", finished=False)
    await g.buzz(press(who(2, "Player"), time.time() + .2), who(2, "Player")); await asyncio.sleep(.01); assert g.phase == "bot" and "LeBot was first" in told[-1]
    await g.buzz(press(who(2, "Player"), g.buzzed_at - .1), who(2, "Player")); assert g.phase == "human" and g.who.id == 2 and g.q.mode == "human"
    await g.buzz(press(who(3, "Other"), time.time()), who(3, "Other")); await asyncio.sleep(.01); assert told[-1] == "Player was first." and g.who.id == 2; await ev(type="answer", guess="7", p=.9); assert g.phase == "human"; await g.close()
    assert all(bot.TYPED.fullmatch(x) for x in ("b", "Buzz", "BUZZZ!", " buz ")) and not any(bot.TYPED.fullmatch(x) for x in ("", "bro", "buzz him", "I buzzed"))
    # the "can't hear you" note is not for a reader who was heard a moment ago
    g = bot.Game(VC(), CH(), who(1, "Reader")); await g.start(); CH.said.clear(); g.audio(1, loud); g.q.heard_at = None; await g.deaf(g.q); assert not CH.said
    g.reader_at = -1e9; await g.deaf(g.q); assert "can't hear" in CH.said[-1]; await g.close()
    # the bar follows the opponents: later against slow ones, sooner against fast and accurate ones; a fixed confidence stays; undo forgets
    lo, hi = bot.best_bar([(.88, "right")] * 12), bot.best_bar([(.88, "LeBot")] * 12); print("bar: start", bot.best_bar([]), "fast opponent", lo, "slow", hi); assert lo <= .80 < bot.best_bar([]) <= hi
    g = bot.Game(VC(), CH(), who(1, "Reader")); await g.start(); first = g.q.bar; assert g.pace() is None and g.q.reads is None
    for k in range(9):
        await g.human(who(2, "Player")); await g.judge("right")
    assert g.q.bar < first and len(g.seen) == 9; await g.take_back(); assert len(g.seen) == 8; await g.judge("right")
    for k in range(3):                                  # the reader says two more words, then "LeBot" after 2 s
        await ev(type="buzz", why="sure", heard="a b", finished=False); q = g.q; await ev(type="heard", text="a b" + " c d"); q.read, q.go_at = .9, q.beep_at + 2.0
        await ev(type="heard", text="a b c d LeBot"); assert q.read == .9; await ev(type="answer", guess="7", p=.9); await g.judge("right")
    assert np.allclose(g.pace(), (.9, 2.6)) and g.q.reads == g.pace() and g.seen[-1][1] == "LeBot"; await g.close()
    g = bot.Game(VC(), CH(), who(1, "Reader"), confidence=75); g.seen = [(.75, "LeBot")] * 9; assert g.bar() == 75; await g.close()
    # fast:True asks the server for the fast mode stream; the panel names it
    g = bot.Game(VC(), CH(), who(1, "Reader"), fast=True); await g.start(); assert g.q.fast; await g.close()
    assert "turbo " in bot.insight({**g.traces[-1], "rows": [("check", 1.0, "turbo", "Iron", .9, 3)]}).description
    # insights:True puts the panel on the question's own message, for everyone, and the ruling still reaches it after the next question opened
    g = bot.Game(VC(), CH(), who(1, "Reader"), insights=True); await g.start(); assert g.q.think; await ev(type="check", t=2.5, quick=False, a="Light", p=.9, n=1); await ev(type="thought", t=2.9, text="Nothing is *faster*.", a="Light", p=.9)
    await ev(type="buzz", why="steady", heard="x", finished=False, t=3); await ev(type="answer", guess="Light", p=.9, t=5); await ev(type="verdict", right=True); assert g.n == 2 and len(g.panels) == 2
    await g.close(); CH.said.clear(); await asyncio.wait_for(g.public, 4); shown = [x.description for x in CH.said if not isinstance(x, str)]; assert any("Light" in x and "right, +4" in x and "Nothing is" in x for x in shown), CH.said
    shutil.rmtree(bot.GAMES)
    print("game ok")
asyncio.run(main())
