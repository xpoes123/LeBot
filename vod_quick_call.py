"""One Sonnet or Haiku check through claude -p, in the thinking (now) or answer-only (terse) form."""
import json, re, subprocess
import odds

TERSE = odds.ASK.replace('For calculations put the brief arithmetic in "work", otherwise leave "work" out. ', '').replace('{"work": "...", "a": "answer", "p": 0-100}', '{"a": "answer", "p": 0-100}') + " Answer instantly from recall, in as few words as possible."
WAYS = {"sonnet now": ("claude-sonnet-5-6", odds.ASK), "sonnet terse": ("claude-sonnet-5-6", TERSE), "haiku now": ("claude-haiku-5-5", odds.ASK), "haiku terse": ("claude-haiku-5-5", TERSE)}
assert TERSE.count("work") == 1, TERSE       # only "work out the right content" remains


def one(job):
    way, q, heard, c = job
    model, prompt = WAYS[way]
    for _ in range(2):
        try:
            r = subprocess.run(["claude", "-p", "--model", model, "--effort", "low", "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--output-format", "json"],
                               input=prompt + "\n\n" + json.dumps({"category": q["cat"], "heard": heard}), capture_output=True, text=True, timeout=60)
            d = json.loads(r.stdout); g = json.loads(re.search(r"\{.*\}", d["result"], re.S).group())
            c.update(a=odds.fix_letter(str(g["a"]), heard), p=float(g["p"]) / 100, lat=d["duration_api_ms"] / 1000, out=d["usage"]["output_tokens"], model=list(d.get("modelUsage", {})))
            return
        except Exception as e:
            c["err"] = (repr(e) + (r.stdout[:200] if "r" in dir() else ""))[:300]
