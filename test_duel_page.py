"""Browser check of duel.html with replayed server messages: python3 test_duel_page.py <folder holding m5.wav, 48 kHz fake microphone audio>"""
import asyncio, json, sys, pathlib
from playwright.async_api import async_playwright
S = sys.argv[1] if __name__ == "__main__" else ""; HTML = pathlib.Path("duel.html").read_text()
WORDS = "Physics, short answer. What property is a measure of the average kinetic energy of the particles in a substance?"
async def one(p, name, size):
    b = await p.chromium.launch(args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", f"--use-file-for-fake-audio-capture={S}/m5.wav%noloop"])
    try:
        g = await b.new_page(viewport=size); g.set_default_timeout(9000); errs, audio = [], []
        g.on("pageerror", lambda e: errs.append(str(e)))
        T = lambda i: g.text_content("#" + i)
        async def html(r): await r.fulfill(body=HTML, content_type="text/html")
        await g.route("**/duel", html)
        if name != "nokey":
            async def talk(ws):
                w = WORDS.split()
                for i in range(3, len(w) + 1):
                    ws.send(json.dumps({"type": "heard", "text": " ".join(w[:i]), "t": i / 3})); await asyncio.sleep(.12)
                if name != "human":
                    ws.send(json.dumps({"type": "buzz", "why": "sure", "heard": " ".join(w[:-3])})); await asyncio.sleep(.2)
                    ws.send(json.dumps({"type": "answer", "guess": "Temperature", "p": .97}))
            def ws(w): w.on_message(lambda m: audio.append(m)); asyncio.ensure_future(talk(w))
            await g.route_web_socket("**/play**", ws)
        await g.goto("http://127.0.0.1:7899/duel"); assert not await g.is_visible("#judge"); await g.click("#go")
        if name == "nokey":
            await g.wait_for_selector("#warn", state="visible"); assert "key" in await T("warn"); assert not await g.is_visible("#judge")
        elif name == "human":
            await g.wait_for_function("document.querySelector('#heard').textContent.length > 60"); await g.keyboard.press("Space")
            assert await T("big") == "Player buzzed"; await g.click("#neg")
            assert (await T("sb"), await T("sp")) == ("4", "0") and await g.is_enabled("#again")
            await g.click("#undo"); assert await T("sb") == "0"
        else:
            await g.wait_for_selector("#judge", state="visible"); assert await T("big") == "Temperature"
            await g.screenshot(path=f"{S}/duel-{name}.png", full_page=True)
            await g.click("#neg"); assert await T("sp") == "4"
            await g.keyboard.press("Escape"); await g.click("#hb"); await g.click("#ok"); assert await T("sp") == "8", await T("sp")
            await g.click("#go"); await g.wait_for_selector("#judge", state="visible"); await g.click("#ok"); assert await T("sb") == "4"
            pathlib.Path(f"{S}/{name}.webm").write_bytes(b"".join(audio[:len(audio)//2]))
        assert not errs, errs; assert not await g.evaluate("document.documentElement.scrollWidth > innerWidth")
        return name, "ok", len(audio), "audio chunks"
    except Exception as e:
        return name, "FAILED", repr(e)[:300], errs, await T("big"), await T("warn")
    finally:
        await b.close()
async def main():
    D, M = {"width": 1280, "height": 900}, {"width": 390, "height": 844}
    async with async_playwright() as p:
        for r in await asyncio.gather(one(p, "desk", D), one(p, "phone", M), one(p, "human", D), one(p, "nokey", D)): print(*r)
if __name__ == "__main__":
    asyncio.run(main())
