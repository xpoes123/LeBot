"""One Sonnet or Haiku check through claude -p, in the thinking (now) or answer-only (terse) form."""
import json, os, re, subprocess
import odds

TERSE = odds.ASK.replace('For calculations put the brief arithmetic in "work", otherwise leave "work" out. ', '').replace('{"work": "...", "a": "answer", "p": 0-100}', '{"a": "answer", "p": 0-100}') + " Answer instantly from recall, in as few words as possible."
WAYS = {"sonnet now": ("claude-sonnet-5-6", odds.ASK), "sonnet terse": ("claude-sonnet-5-6", TERSE), "haiku now": ("claude-haiku-5-5", odds.ASK), "haiku terse": ("claude-haiku-5-5", TERSE)}
NUMBERS = '"Identify all" and ordering questions: answer with the numbers.'
FREE = ('"Identify all" and ordering questions: do not wait for the items. Once every item is known, answer with the numbers. Before that, answer in words that will single out the right answer whatever items '
        'are read: name the specific exception or members from what you know the writer is likely to list ("all but hydroboration", "only the Coriolis and centrifugal forces"), or mix numbers, names and "the other one" '
        '("1, blueschist, the other one"). It must be definite: restating the question ("the ones that are elastic") is wrong. p is the chance that this picks out exactly the right set or order once all the items are read.')
WAYS |= {"think free": ("claude-sonnet-5-6", odds.ASK.replace(NUMBERS, FREE)), "quick free": ("claude-sonnet-5-6", TERSE.replace(NUMBERS, FREE))}
CONTENT = "if no choice has been read, answer with the content."
WORDS = ("if no choice has been read, a spoken answer counts only if it is the right choice WORD FOR WORD, and you have not heard the wording: answer with the likeliest exact wording of the right choice (the shortest form that fits the "
         "question's grammar, no explanation, no parentheses), and let p be the chance that the wording matches exactly.")
WAYS |= {"think exact": ("claude-sonnet-5-6", odds.ASK.replace(CONTENT, WORDS)), "quick exact": ("claude-sonnet-5-6", TERSE.replace(CONTENT, WORDS))}
WAYS["opus5"] = ("claude-opus-5", WAYS["quick exact"][1])         # thinking off: the real API answers in 0.46 s median
assert all(WORDS in WAYS[w][1] for w in ("think exact", "quick exact"))
assert all(FREE in WAYS[w][1] for w in ("think free", "quick free"))
assert TERSE.count("work") == 1, TERSE       # only "work out the right content" remains


def one(job):
    way, q, heard, c = job
    model, prompt = WAYS[way]
    for _ in range(2):
        try:
            r = subprocess.run(["claude", "-p", "--model", model, "--effort", "low", "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--output-format", "json"],
                               input=prompt + "\n\n" + json.dumps({"category": q["cat"], "heard": heard}), capture_output=True, text=True, timeout=60,
                               env={**os.environ, "MAX_THINKING_TOKENS": "0"} if way == "opus5" else None)
            d = json.loads(r.stdout); g = json.loads(re.search(r"\{.*\}", d["result"], re.S).group())
            c.update(a=odds.fix_letter(str(g["a"]), heard), p=float(g["p"]) / 100, lat=d["duration_api_ms"] / 1000, out=d["usage"]["output_tokens"], model=list(d.get("modelUsage", {})))
            return
        except Exception as e:
            c["err"] = (repr(e) + (r.stdout[:200] if "r" in dir() else ""))[:300]
