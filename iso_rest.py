"""The rest of the ISOBowl and Stanford/JHU/DASONI tossups with human buzzes, run like iso.json / ssb.json were (iso_levels.py, vod_levels.py):
Sonnet by claude -p every two words, odds.ASK, graded by vod_ready.grade with Sonnet as the judge (the originals used Opus 5.6).
Sonnet 5.6 only, subscription only, 4 calls at a time, stops at a usage limit.
  python3 iso_rest.py [N]     up to the first N questions of the fixed order, counting those done (default 330) -> ~/data/lebot/levels/{iso,ssb}-rest.json; rerun to resume
  python3 iso_rest.py check   ask 5 already-done questions again and compare (writes nothing there)"""
import collections, json, os, random, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import iso_levels as I, vod_levels as V, odds
import vod_cuts as C, vod_ready as R

WAYS, MODEL, OUT, SEED, GRADE_EVERY = 4, odds.BRAINS["sonnet"][0], I.OUT, 11, 5
CLI = ["--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence", "--output-format", "json"]
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}
GATE, STOP = threading.Semaphore(WAYS), threading.Event()
STATS = {"calls": 0, "grade_calls": 0, "usd": 0.0, "models": collections.Counter()}     # models: what each call really used
GRADING = []                    # graders waiting for a slot: checks let them in first, or a grade waits for the whole queue


class Halt(BaseException):      # not an Exception: the graders' retry loops must not swallow it
    pass


def cli(model, prompt, timeout, extra=(), env=ENV):
    while GRADING and "MAX_THINKING_TOKENS" not in env and not STOP.is_set():
        time.sleep(.1)
    with GATE:
        if STOP.is_set():
            raise Halt("stopping")
        r = subprocess.run(["claude", "-p", "--model", model, *extra, *CLI], input=prompt, capture_output=True, text=True, timeout=timeout, env=env)
    d = json.loads(r.stdout) if r.stdout.startswith("{") else {"is_error": True, "result": (r.stdout + r.stderr)[:300]}
    STATS["usd"] += d.get("total_cost_usd") or 0
    STATS["models"].update(d.get("modelUsage", {}).keys())
    if d.get("is_error") or r.returncode:
        msg = f"{d.get('api_error_status')} {str(d.get('result'))[:300]}"
        if re.search(r"(?i)\b(401|403|429)\b|limit|credit|log ?in|authenticat", msg):
            STOP.set()
            raise Halt(msg)
        raise RuntimeError(msg)
    return d


def judge(prompt, model):
    """vod_cuts.claude, locked down and counted, always on MODEL whatever the grader asks for"""
    STATS["grade_calls"] += 1
    GRADING.append(1)
    try:
        d = cli(MODEL, prompt, 280, env={**ENV, "MAX_THINKING_TOKENS": "0"})
    finally:
        GRADING.pop()
    return json.loads(re.search(r"\{.*\}", d["result"], re.S).group())


C.claude = judge


def one(cat, c):
    """vod_rough.one, plus the model that answered and the date"""
    for _ in range(3):
        try:
            STATS["calls"] += 1
            d = cli(MODEL, odds.ASK + "\n\n" + json.dumps({"category": cat, "heard": c["heard"]}), 60, ("--effort", "low"))
            g = json.loads(re.search(r"\{.*\}", d["result"], re.S).group())
            c.update(a=odds.fix_letter(str(g["a"]), c["heard"]), p=float(g["p"]) / 100, lat=round(d["duration_api_ms"] / 1000, 2),
                     model=list(d.get("modelUsage", {})), date=str(date.today()))
            c.pop("err", None)
            return
        except Exception as e:
            c["err"] = repr(e)[:120]


def sources():
    """{"iso": {id: q}, "ssb": {id: q}}, and the same cuts as the originals"""
    Q, L = I.load()
    q2, l2 = V.load()
    ssb = {"|".join(k): q for k, q in q2.items()}
    buzzed = {"iso": {str(i) for _, i, _, e in L if e is not None}, "ssb": {"|".join(k) for k, _, _, e, _ in l2 if e is not None}}
    return {"iso": {str(i): q for i, q in Q.items()}, "ssb": ssb}, buzzed


def cuts(src, q):
    marks = [*range(5, len(q["words"]), 2), len(q["words"])]
    if src == "iso":
        return I.prompts(q, marks)
    head = q["cat"].replace("_", " ").title() + (", multiple choice. " if q["mc"] else ", short answer. ")
    return [{"t": round(m / V.WPS + .06, 2), "k": m, "heard": head + " ".join(q["words"][:m])} for m in marks]


def queue(Q, buzzed):
    """every tossup with a human buzz and no checks yet, one per question text, in one fixed random order"""
    text = lambda s, k: " ".join(Q[s][k]["words"])
    seen = {text(s, k) for s in Q for k in json.loads((OUT / f"{s}.json").read_text()) if k in Q[s]}
    todo = [(s, k) for s in ("iso", "ssb") for k in sorted(buzzed[s] & Q[s].keys())]
    random.Random(SEED).shuffle(todo)
    out = []
    for s, k in todo:
        if text(s, k) not in seen:
            seen.add(text(s, k)); out.append((s, k))
    return out


def save(src, res):
    f = OUT / f"{src}-rest.json"
    f.with_suffix(".tmp").write_text(json.dumps(res))
    f.with_suffix(".tmp").replace(f)


def grade(Q, done, keys):
    pairs = [(Q[s][k], c) for s, k in keys for c in done[s][k] if "a" in c and "ok" not in c]
    if pairs:
        R.grade(pairs)
        for _, c in pairs:
            if "ok" in c:
                c["grader"] = MODEL
        for s in {s for s, _ in keys}:
            save(s, done[s])


def run(cap):
    Q, buzzed = sources()
    done = {s: json.loads(f.read_text()) if (f := OUT / f"{s}-rest.json").exists() else {} for s in Q}
    allq = queue(Q, buzzed)
    todo = [(s, k) for s, k in allq[:cap] if k not in done[s]]
    checks = sum(len(cuts(s, Q[s][k])) for s, k in todo)
    print(f"{len(allq)} questions in all, {sum(k in done[s] for s, k in allq)} done, cap {cap}, asking {len(todo)} ({checks} checks)", flush=True)
    t0, n_done, n_checks, failed, ungraded = time.time(), 0, 0, 0, [(s, k) for s in done for k in done[s]]
    ex = ThreadPoolExecutor(WAYS)
    try:
        grade(Q, done, ungraded)
        ungraded, jobs = [], []
        for s, k in todo:
            cs = cuts(s, Q[s][k])
            jobs.append((s, k, cs, [ex.submit(one, Q[s][k]["cat"], c) for c in cs]))
        for s, k, cs, futures in jobs:
            for f in futures:
                f.result()
            bad = sum("lat" not in c for c in cs)
            if bad == len(cs):
                raise Halt(f"every check failed: {cs[0].get('err')}")
            failed += bad
            done[s][k] = cs
            save(s, done[s])
            ungraded.append((s, k)); n_done += 1; n_checks += len(cs)
            if len(ungraded) >= GRADE_EVERY or n_done == len(todo):
                grade(Q, done, ungraded)
                ungraded = []
                s_q = (time.time() - t0) / n_done
                print(f"{time.strftime('%H:%M:%S')} {n_done}/{len(todo)} questions, {n_checks} checks, failed {failed} | {s_q:.1f} s and {(STATS['calls'] + STATS['grade_calls']) / n_done:.1f} calls a question "
                      f"({STATS['grade_calls']} grading) | left {s_q * (len(todo) - n_done) / 3600:.1f} h | list price ${STATS['usd']:.2f} | models {dict(STATS['models'])}", flush=True)
    except (Halt, Exception) as e:
        STOP.set()
        ex.shutdown(wait=True, cancel_futures=True)
        print(f"STOPPED: {e!r}"[:500], f"\nwritten so far: " + ", ".join(f"{s} {len(done[s])}" for s in done), "| resume: python3 iso_rest.py", flush=True)
        sys.exit(1)
    ex.shutdown()
    print("finished:", ", ".join(f"{s}-rest {len(done[s])} questions, {sum(map(len, done[s].values()))} checks" for s in done), "| failed checks", failed, flush=True)


def regrade():
    """the Sonnet judge on answers the originals graded with Opus, 60 questions"""
    Q, _ = sources()
    pairs = []
    for s in ("iso", "ssb"):
        old = json.loads((OUT / f"{s}.json").read_text())
        pairs += [(Q[s][k], o) for k in random.Random(2).sample(sorted(old), 30) for o in old[k] if "ok" in o]
    new = [(q, {"a": o["a"]}) for q, o in pairs]
    R.grade(new)
    for mc in (True, False):
        x = [(o["ok"], c["ok"]) for (q, o), (_, c) in zip(pairs, new) if q["mc"] == mc]
        print("multiple choice" if mc else "short answer", "agree", sum(a == b for a, b in x), "of", len(x), "| Opus right, Sonnet wrong", sum(a and not b for a, b in x), "| the reverse", sum(b and not a for a, b in x))
    print("calls", STATS["grade_calls"], dict(STATS["models"]))


def check():
    Q, _ = sources()
    rnd, pairs = random.Random(1), []
    for s, n in (("iso", 3), ("ssb", 2)):
        old = json.loads((OUT / f"{s}.json").read_text())
        for k in rnd.sample(sorted(old), n):
            new = cuts(s, Q[s][k])
            assert [(c["t"], c["k"], c["heard"]) for c in new] == [(c["t"], c["k"], c["heard"]) for c in old[k]], (s, k, "cuts differ")
            pairs += [(Q[s][k], o, c) for o, c in zip(old[k], new)]
    with ThreadPoolExecutor(WAYS) as ex:
        list(ex.map(lambda x: one(x[0]["cat"], x[2]), pairs))
    again = [(q, {"a": o["a"]}, o) for q, o, _ in pairs]         # the stored answers, regraded
    R.grade([(q, c) for q, _, c in pairs] + [(q, a) for q, a, _ in again])
    pairs = [(q, o, c) for q, o, c in pairs if "a" in c]
    norm = lambda a: re.sub(r"[^a-z0-9]", "", a.lower())
    dp = sorted(abs(o["p"] - c["p"]) for _, o, c in pairs)
    print(len(pairs), "checks | same answer text", sum(norm(o["a"]) == norm(c["a"]) for _, o, c in pairs), "| same grade", sum(o["ok"] == c["ok"] for _, o, c in pairs),
          "| right old/new", sum(o["ok"] for _, o, _ in pairs), sum(c["ok"] for *_, c in pairs))
    print("stated confidence, |new - old|: mean %.3f median %.2f 90th %.2f | signed mean %+.3f" % (sum(dp) / len(dp), dp[len(dp) // 2], dp[len(dp) * 9 // 10], sum(c["p"] - o["p"] for _, o, c in pairs) / len(dp)))
    print("median latency old/new", sorted(o["lat"] for _, o, _ in pairs)[len(pairs) // 2], sorted(c["lat"] for *_, c in pairs)[len(pairs) // 2])
    print("stored answers regraded: agree", sum(a["ok"] == o["ok"] for _, a, o in again), "of", len(again))
    print("final cut of each question right, old/new:", [(o["ok"], c["ok"]) for q, o, c in pairs if o["k"] == len(q["words"])], "| model", pairs[0][2]["model"], "| list price $%.2f" % STATS["usd"])


if __name__ == "__main__":
    globals()[sys.argv[1]]() if sys.argv[1:] in (["check"], ["regrade"]) else run(int(sys.argv[1]) if sys.argv[1:] else 330)
