"""The brain. Stem-first, the way an elite Science Bowl player actually plays:

  1. predict the answer from the STEM ALONE (blind to the options) -> commits to
     knowledge instead of pattern-matching whichever option looks best.
  2. map that prediction onto W/X/Y/Z.

Confidence = self-consistency on the *letter*: sample the stem-answer N times, map
each to a letter, fraction agreeing = confidence. Anthropic exposes no logprobs, so
sampling is the only calibrated signal. Letter-level agreement (not phrase-level)
absorbs harmless wording differences ("mitochondria" vs "the mitochondrion").
"""

import json
import os
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic

import sequences

# ponytail: minimal .env loader (KEY=VALUE lines); real env vars win
_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_ENV):
    for _line in open(_ENV):
        _k, _, _v = _line.strip().partition("=")
        if _k and _v and not _k.startswith("#"):
            os.environ.setdefault(_k, _v)

LETTERS = ["W", "X", "Y", "Z"]
# live play reads Deepgram's transcript: words get mis-heard ("zero Loretz length" for zero rest length)
ASR_NOTE = ("This is a LIVE SPEECH TRANSCRIPT: words are often mis-heard as similar-sounding words or merged "
            "(e.g. \"for tea\" for \"forty\"). Read every word as the similar-sounding word that makes sense in a "
            "science question before deciding anything.\n\n")
MODEL = os.environ.get("LEBOT_MODEL", "claude-sonnet-4-6")       # System 2: thinking
FAST = os.environ.get("LEBOT_FAST", "claude-haiku-4-5-20251001")  # System 1: subconscious
GUESS = os.environ.get("LEBOT_GUESS", "claude-opus-4-8")  # running guesser: Opus 41% vs Sonnet 35% per tick, 0.94 s vs 1.04 s
# Homelab Ollama (Tailscale) for the offline judge only; empty OLLAMA_URL = disabled.
# num_ctx must stay 16384: the GPU is shared and any other value forces a model reload.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:12b")
OLLAMA_TIMEOUT = float(os.environ.get("OLLAMA_TIMEOUT", "15"))
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "16384"))
_client = None  # lazy: so consensus()/LETTERS import without an API key (--dry)


def _get_client():
    global _client
    if _client is None:
        # max_retries rides out transient 429/5xx/529 overloads with the SDK's
        # built-in exponential backoff (overnight batch runs hit 529 constantly).
        _client = anthropic.Anthropic(max_retries=8)  # reads ANTHROPIC_API_KEY
    return _client

SB_CONTEXT = """The U.S. National Science Bowl is a prestigious academic quiz \
competition for high-school teams; its questions are rigorous and routinely reach \
early-college material (modern physics, organic chemistry, multivariable calculus, \
biochemistry, named theorems and phenomena). Every question has ONE specific intended \
answer — a precise scientific term, name, law, constant, value, or named phenomenon \
(e.g. "tetrahedral", "Avogadro constant", "allosteric inhibition"), never a vague \
description. Reach for the specific advanced concept, not a generic one. CRUCIALLY, the \
answer is NEVER the broad topic or field the question is plainly about: a question \
concerning inbreeding, entropy, or natural selection does not have "inbreeding"/"entropy"/ \
"natural selection" as its answer — that is the SUBJECT, and the answer is the specific \
term, quantity, or name it asks FOR (here, a coefficient VALUE like 1/4). If your candidate \
is just the topic word the stem is already about, it is wrong; if you cannot yet name the \
specific intended answer, reply UNKNOWN rather than naming the subject area."""

# The Science Bowl meta, imparted to the model. Tier 1 = how you win; Tier 2 =
# last-resort tells used ONLY when the science is unknown.
META = SB_CONTEXT + """ You are an elite player answering a MULTIPLE-CHOICE \
toss-up worth 4 points, in a live buzz race against other experts. The moderator \
reads the question stem, then four options aloud in order: W, X, Y, Z. You may buzz \
the instant you know the answer.

How elite players win:
- KNOW IT FROM THE STEM. Most non-computational questions ("...is called what?", \
"which structure does X?") have one answer you can name before any option is read. \
Decide from the stem, then buzz the moment the matching option is read, even if it \
is the first one.
- COMPUTE ONLY WHEN FORCED. If the question needs a calculation, hear it fully.
- NEGATION FLIPS EVERYTHING. Watch for NOT / EXCEPT / LEAST / INCORRECT; the answer \
is the odd one out.
- "BEST describes/explains" means several options are plausible; choose the most \
precise and complete, not merely true.

Last-resort tells, ONLY when you do not know the science:
- Options are usually structured: numbers in order (watch units and orders of \
magnitude), or one textbook-correct term among plausible-sounding distractors.
- Prefer the most specific, technically precise option; eliminate options that are \
true statements but do not answer THIS question.
- When you DO know the science, ignore option structure and answer from knowledge.

Category for this question: {category}."""


def _norm(s):
    return s.strip().strip(".").lower()


def subconscious(prefix, category):
    """System 1: fast gut answer on a partial question. Haiku, temp 0, ~250ms.

    Returns a short normalized phrase, or None if it can't tell yet. Run this on
    every word tick; the answer holding stable across ticks IS the confidence.
    """
    text = _call(
        "You are an elite Science Bowl player's gut instinct. Answer fast.",
        f"Category: {category}. Partial Science Bowl question (may be cut off):\n"
        f"{prefix}\n\nYour single best 1-3 word answer, or '?' if you cannot tell yet.",
        max_tokens=16, temperature=0.0, model=FAST,
    )
    n = _norm(text)
    return None if not n or n.startswith("?") else n


def gate(prefix, options, category):
    """The BUZZER (System 1). Not an answerer: judges 'is this gettable yet?'.

    Haiku, every word, temp 0. Options are known up front; only the stem streams in.
    -> True if a top player could already commit to an answer. v0 = prompt; v1 = a
    classifier trained on buzzes.csv word_index.
    """
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    text = _call(
        "You are a National Science Bowl buzzer reflex. You do NOT answer; you only "
        "decide whether there is now enough information to buzz.",
        f"Category: {category}. The four options are known:\n{opts}\n\n"
        f"Question stem heard SO FAR (more words may follow):\n{prefix}\n\n"
        "Could a top player already pick the correct option with confidence? "
        "Reply YES or NO only.",
        max_tokens=8, temperature=0.0, model=FAST,
    )
    return text.strip().upper().startswith("Y")


def anticipate(prefix, options, category, n=5):
    """Question anticipation (the core idea). Given a CUT-OFF stem, predict where the
    question is going and which option it will land on. Sampled n times.

    Agreement across samples = confidence: once the identifying clue is heard, every
    plausible completion converges on one option -> buzz, even mid-sentence.
    Returns n letters (each W/X/Y/Z or 'NONE'). Uses the fast model (runs every word).
    """
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    system = META.format(category=category)

    def one(_):
        letter = _call(
            system,
            f"This Science Bowl question is CUT OFF mid-reading:\n\"{prefix}...\"\n\n"
            f"Options (known in advance):\n{opts}\n\n"
            "Anticipate how the question will finish and which option it is heading "
            "toward. If the answer is already determined, give its letter; if it is "
            "still ambiguous, reply NONE. Reply with ONLY W, X, Y, Z, or NONE.",
            max_tokens=16, temperature=0.8, model=FAST,
        ).upper()
        return letter[0] if letter and letter[0] in LETTERS else "NONE"

    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(one, range(n)))


META_SA = SB_CONTEXT + """ You are an elite player answering a SHORT-ANSWER toss-up in \
a live buzz race. Toss-ups are pyramidal: early words give general clues that narrow to \
one answer, so commit as soon as the answer is determined, before the question finishes. \
Recall questions are often answerable from the key concept alone; computational \
questions need the full setup. There is a POINT PENALTY for a wrong interrupt, so only \
commit when genuinely confident. Category: {category}.

CRITICAL — numbered-list questions: when the question presents a numbered list \
(e.g., "1) Azimuthal; 2) Magnetic; 3) Spin") and asks you to ORDER or IDENTIFY items, \
give ONLY the item numbers in your answer (e.g., "3, 1, 2" or "1, 3"), never the names. \
This is the required Science Bowl answer format for these questions.

CRITICAL — "must"/"always"/"necessarily" questions: for "identify all that MUST/ALWAYS \
[do X]" questions, include an item ONLY if the property is GUARANTEED, not merely \
possible. A relationship that CAN hold does not mean it MUST (e.g. raising significance \
raises power, but power can also rise via sample size, so significance need not increase). \
If none of the items are guaranteed, the answer is "0" (none) — this is a valid and \
common answer; do not force-pick an item just because the format lists several.

CRITICAL — multi-select ("identify all") questions: evaluate EACH numbered item \
INDEPENDENTLY as true/false, then report the COMPLETE set that qualifies (most answers are \
a PAIR; "0"/none and all are equally valid — do not force a nonzero answer). While items \
are STILL being read, do NOT commit a partial set: either answer by exclusion (below) or \
reply UNKNOWN until you can give the whole answer. Once EVERY item has been read, always \
give your best complete set — never abstain on a fully-read question.
ANSWER EARLY BY EXCLUSION — the key skill for "identify all" questions with a GENERAL \
RULE and a famous EXCEPTION. The stem states the item count, so you do NOT need to hear \
every item:
- Before any items have been read: reply UNKNOWN (you cannot name an exception you have \
not heard).
- The MOMENT you hear the EXCEPTION item (one you know breaks the general rule), answer \
EXACTLY "all except <that item's name>" — every other item follows the rule, so you commit \
without hearing the rest. (Use "none except <name>" if instead only the exceptions qualify.) \
NEVER write index numbers for items you have not yet heard.
- Only once ALL items have been read aloud may you answer with an index list like "1, 3".
Example: "identify all 3 amino acids that are chiral: 1) Alanine, 2) Glycine, 3) ..." — \
glycine is the sole achiral amino acid, so the instant you hear glycine answer "all except \
glycine", before item 3 is read. Only use exclusion when you are CERTAIN of the general rule.

CRITICAL — multiple-choice questions: some questions are multiple choice — the stem is \
followed by four options read IN ORDER and labelled W, X, Y, Z (e.g. "W, Crab Nebula; X, \
Ring Nebula; Y, Trifid Nebula; Z, Wild Duck Cluster"). For these you must answer with the \
option's LETTER, given as the letter and the option name (e.g. "X (Ring Nebula)"). Work out \
the correct option from your own knowledge — do not just pattern-match the wording. Watch \
for NOT / EXCEPT / LEAST / INCORRECT: then the answer is the odd one out. TIMING: if the STEM \
alone already determines the answer — you know what the correct choice must SAY — give that \
answer now as a short description/concept (e.g. "centripetal grows relative to tangential"), \
even before the options are read; do NOT abstain just because W/X/Y/Z haven't been read yet. \
Once you hear the options, convert to the matching option's LETTER (e.g. "X (arid)"). Reply \
UNKNOWN only when the stem does NOT yet determine the answer. Once all four options (through \
Z) have been read, ALWAYS give your best letter — never abstain on a fully-read question. If \
your knowledge answer isn't among the options, pick the closest.

ANSWER FORM (Science Bowl scoring): for a MULTIPLE-CHOICE question the answer is the option \
LETTER with its name in parentheses (e.g. "Y (arid)"). Otherwise give the NAME of a concept, \
not a description ("Newton's second law", not "F=ma"; canonical symbols like "c" are fine). \
For a person, LAST NAME ONLY ("Einstein"). OMIT units unless the question demands them. \
Numbers in exact simplest form — no scientific notation, no repeating decimals (use \
fractions). A chemical formula is only acceptable when the compound has no isomers (use the \
name otherwise). Keep it to the bare answer term — never a sentence."""


def _clean_answer(r):
    """Force terse: a buzz answer is a term/value, never a sentence/explanation."""
    r = r.strip().strip('"').strip("#* ").strip()
    if not r or r.upper().startswith("UNKNOWN"):
        return "UNKNOWN"
    r = r.split("\n")[0]
    # drop a lead-in like "The answer is" / "Answer:" the model sometimes prepends
    r = re.sub(r"(?i)^(the\s+)?answer\s+is\s*:?\s*|^answer\s*:\s*", "", r).strip()
    r = re.split(r"\s+(?:\(|—|–|-\s|,\s*which\b|because\b|since\b|is\b|are\b|refers\b)", r)[0]
    r = r.strip().strip(".").strip()
    if not r:
        return "UNKNOWN"
    # reasoning leaks: a trailing colon leads into an explanation ("For n = 3:"); a
    # sentence opener followed by more words is a truncated explanation, not a term.
    if r.endswith(":"):
        return "UNKNOWN"
    if re.match(r"(?i)(for|in the|since|because|if|when|as the|according|assuming|"
                r"we|let|first|note that|given|thus|therefore|so the)\b[\s,]+\S+", r):
        return "UNKNOWN"
    if re.match(r"(?i)(the (question|problem|answer)|i|i'm|let me|we|this)\b", r):   # meta-talk, not a term
        return "UNKNOWN"
    # a dangling connective/preposition at the end = truncated mid-phrase, not a clean
    # term (excludes "a"/"an" so "vitamin A", "plan B" survive)
    if re.search(r"(?i)\s(and|or|of|the|to|with|for|by|in|on|at|that|which|as)$", r):
        return "UNKNOWN"
    # a real short answer is brief; a long string means it explained -> not a clean commit
    return "UNKNOWN" if len(r.split()) > 7 or not r else r


def anticipate_sa(prefix, category, n=1, model=None, force=False):
    """Short-answer anticipation: predict the free-text answer from a cut-off stem.
    Returns n predictions (each a TERSE answer, or 'UNKNOWN'). model=FAST for low latency."""
    sys = META_SA.format(category=category)

    def one(_):
        r = _call(
            sys,
            f"{ASR_NOTE}This SHORT-ANSWER question is cut off mid-reading:\n\"{prefix}...\"\n\n"
            "Give ONLY the answer itself — a single term, name, or value, at most a few "
            "words (e.g. \"mitochondria\", \"contact metamorphism\", \"36 mph\"). "
            "NO sentence, NO explanation, do not write \"X is...\". "
            + ("Even if unsure, give your single best guess — never UNKNOWN.\nAnswer:" if force
               else "If not yet determinable, reply UNKNOWN.\nAnswer:"),
            max_tokens=12, temperature=0.7, model=model,
        )
        return _clean_answer(r)

    if n == 1:
        return [one(0)]
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(one, range(n)))


_MC_OPT = re.compile(r"(?i)(?:^|[\s.,;:?])w[,.:)]?\s+[a-z0-9]")   # choices start at W; "x, y" alone is algebra
_MC_X = re.compile(r"(?i)(?:^|[\s.,;:])x[,.:)]?\s+[a-z0-9]")


_MC_Y = re.compile(r"(?i)(?:^|[\s.,;:])(?:y|why)[,.:)]?\s+[a-z0-9]")   # "Y, <text>" (ASR may write "why")
# (live ASR often drops the commas: "w wind duration, x wind speed, y fetch")


_MC_STRICT = re.compile(r"(?i)(?:^|[\s.,;:?])w[,.:)]\s")
_MC_SAID = re.compile(r"(?i)multiple[- ]?choice")


def is_mc(prefix):
    """Announced as multiple choice, or choices read with punctuation ("W, ...") — loose letters alone are algebra."""
    return bool(_MC_SAID.search(prefix[:150]) or _MC_STRICT.search(prefix))


def mc_past_y(prefix):
    """Choices W and X are done and Y's text has started: top players buzz here."""
    w = is_mc(prefix) and _MC_OPT.search(prefix)
    x = w and _MC_X.search(prefix, w.end())
    return bool(x and _MC_Y.search(prefix, x.end()))


def mc_commit(prefix, category, k=3):
    """Majority of k parallel commits (Opus takes no temperature, so single answers vary); returns once 2 agree."""
    return _vote_in_time([lambda: _mc_commit_once(prefix, category)] * k, budget=1.6) or "Z"


def _mc_commit_once(prefix, category):
    """Choice Y is being read (W, X done): strong players buzz NOW and decide in the answer window.
    Value-first, like a player: name what the right choice must say from knowledge, then match it to the
    choices heard, allowing for mis-hearing (live ASR turns "fetch" into "Dutch") — never pick a choice
    just because its garbled text happens to fit."""
    r = _call(
        META_SA.format(category=category),
        f"A multiple-choice tossup is being read aloud. This is a LIVE SPEECH TRANSCRIPT: words are often "
        f"mis-heard as similar-sounding words. Choices W and X have been read, Y is being read, Z may not have "
        f"been read yet:\n\"{prefix}...\"\n\n"
        "You have buzzed. First silently restate the question in proper science vocabulary — a word that doesn't "
        "fit is a mis-hearing of the similar-sounding science term (choices included), never a literal word.\n"
        "If the question is COMPARATIVE (which of the following has the most / least / highest / largest ...): the "
        "answer is the best AMONG THE CHOICES, not an absolute record-holder. Choices follow a pattern (e.g. LiBr, "
        "LiI, NaBr -> Z is almost surely NaI; heard only 'LiBr, LiI, Na' -> Y is NaBr and Z is NaI), so complete a "
        "cut-off Y and the unread Z from the pattern, then pick the best of all four.\n"
        "Otherwise: from your own knowledge, what must the correct choice SAY? A choice matches if it means the "
        "same thing or sounds like it; if none of W, X, Y matches, the answer is Z.\n"
        "Reply with ONLY this one line and nothing else: EXPECT: <what the right choice says, or the inferred Z for "
        "comparisons> | LETTER: <W, X, Y or Z>",
        max_tokens=120, temperature=0.0, model=QUICK_MODEL)   # Sonnet thinks aloud past the budget -> no LETTER
    m = re.search(r"LETTER:\s*([WXYZ])\b", r.upper())
    return m.group(1) if m else "Z"


def mc_fast(prefix, category, model=None):
    """Live MC with the choices being read (W, X, Y, Z in order, the last maybe cut off): the option
    LETTER if determinable now — including by elimination on NOT/EXCEPT questions, the moment the
    last unread letter is announced — else UNKNOWN."""
    r = _call(
        META_SA.format(category=category),
        f"A multiple-choice tossup is being read aloud; the choices come in order W, X, Y, Z and the "
        f"last one heard may be cut off. Heard so far:\n\"{prefix}...\"\n\n"
        "Reply with ONLY the letter of the correct choice if you can already tell. "
        "COMPARATIVE questions (which has the most / least / highest / largest ...): never answer before choice Y "
        "has started — a later choice can beat the best one so far; reply UNKNOWN. "
        "Elimination, which strong players use: if the question asks which is NOT / EXCEPT and "
        "W, X and Y have all been read and each is clearly NOT the answer, reply Z right away — "
        "before Z is read. Otherwise reply UNKNOWN.\nLetter:",
        max_tokens=5, temperature=0.0, model=model)
    m = re.match(r"\s*([WXYZ])\b", r.upper())
    return m.group(1) if m else "UNKNOWN"


QUICK_MODEL = "claude-opus-4-8"   # 17/21 calc tossups, median 1.3 s / p90 1.7 s (Sonnet 16/21 at 1.7/2.1 s, Haiku 15/21)


def quick_compute(prefix, category, k=3, bet=False):
    """Answer a computational tossup inside the ~2 s answer window: k parallel Opus solves, majority value
    (one solve is right ~75% of the time on the springs question; wall time ~= one solve)."""
    return _vote_in_time([lambda: _quick_once(prefix, category, bet)] * k, budget=1.8) or "UNKNOWN"


def quick_compute_agreed(prefix, category, k=3):
    """Like quick_compute, betting on the likeliest ask, but None unless two solves agree: decides whether to buzz."""
    votes, ex = [], ThreadPoolExecutor(max_workers=k)
    try:
        for f in as_completed([ex.submit(_quick_once, prefix, category, True) for _ in range(k)]):
            try:
                v = f.result()
            except Exception:
                continue
            if v and v.upper() != "UNKNOWN":
                if any(_norm_ans(v) == _norm_ans(x) for x in votes):
                    return v
                votes.append(v)
        return None
    finally:
        ex.shutdown(wait=False)   # don't sit on a slow third vote


def _vote_in_time(calls, budget):
    """Run the calls in parallel; return as soon as two answers agree, else at `budget` seconds the most common answer
    so far (the answer window is ~2 s — a slow third vote must not sink it). Waits past the budget only if nothing
    has come back yet. UNKNOWN/empty answers don't count."""
    import time
    from concurrent.futures import FIRST_COMPLETED, wait
    ex = ThreadPoolExecutor(max_workers=len(calls))
    pending, got, t0 = {ex.submit(c) for c in calls}, [], time.monotonic()
    try:
        while pending:
            left = budget - (time.monotonic() - t0)
            # within budget: wait up to the deadline; past it: done if we have an answer, else wait for the first one
            timeout = left if left > 0 else (0 if got else None)
            done, pending = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            for f in done:
                try:
                    v = f.result()
                except Exception:
                    continue
                if v and v.upper() != "UNKNOWN":
                    got.append(v)
                    if sum(_norm_ans(x) == _norm_ans(v) for x in got) >= 2:
                        return v
            if got and time.monotonic() - t0 >= budget:
                break
        return max(got, key=lambda v: sum(_norm_ans(x) == _norm_ans(v) for x in got)) if got else None
    finally:
        ex.shutdown(wait=False)


def _norm_ans(v):
    return re.sub(r"\s+", "", (v or "").lower())


def _quick_once(prefix, category, bet=False):
    """One solve: a few terse lines of work, then the value. (solve()'s code-writing path takes 6-9 s and Sonnet
    second-guesses itself past any short budget.)"""
    r = _call(
        META_SA.format(category=category),
        f"{ASR_NOTE}Live buzz race, SHORT-ANSWER computational tossup:\n\"{prefix}\"\n\n"
        + ("If it was cut off before saying what it asks, bet on the quantity it will most likely ask for given this "
           "setup and solve for that. " if bet else "")
        + "Solve it fast: at most 3 terse lines "
        "of work (no restating, no second-guessing), then a final line `ANSWER: <value only>` in exact simplest "
        "form, units omitted.",
        max_tokens=150, temperature=0.0, model=QUICK_MODEL)
    m = re.findall(r"ANSWER:\s*(.+)", r)
    if m:
        return _clean_answer(m[-1])
    n = re.findall(r"=\s*(-?[\d./]+)\s*(?:$|[^\d./^])", r)   # out of room: the last value it computed
    return n[-1] if n else "UNKNOWN"


def is_computational(prefix, category):
    """Numbers present — as digits or, since live ASR writes "two ... nine meters", as words."""
    return category in ("MATH", "PHYSICS", "CHEMISTRY", "ENERGY", "EARTH_SPACE") and bool(
        re.search(r"\d", prefix) or len(_NUMBER_WORDS.findall(prefix)) >= 2)


# no when/where/why: in a tossup they start subordinate clauses ("when plotted on the eightfold way"), not the ask
_ASKED = re.compile(r"(?i)\b(what|which|who|whom|whose|how|name|identify|give|find|calculate|"
                    r"compute|determine|estimate|express|provide|state)\b|\b(this|these)\s+[a-z]")


def asked_yet(prefix):
    """Has the tossup asked something ("what is…") or pointed at its answer ("this element…")? Held out, balanced
    buzzes before that were right 43% of the time (topic guesses), after it 87%."""
    return bool(_ASKED.search(prefix))


_UNIT = (r"(?:(?:kilo|centi|milli|nano|micro|mega)?(?:meter|gram|joule|watt|volt|newton|pascal|liter|hertz|second|mole|ohm|coulomb|tesla)s?"
         r"|amperes?|amps?|kelvins?|degrees|minutes|hours|days|atmospheres?|calories|kilocalories|electron volts|molar|square units)")
_CUE = re.compile(rf"\b(?:in(?: terms of)?|to the nearest(?: whole| tenth of an?| hundredth of an?)?) {_UNIT}(?: (?:per|squared|cubed) [a-z ]+?)?,", re.I)
_NUM = re.compile(r"\d|\b(?:two|three|four|five|six|seven|eight|nine|ten|twelve|twenty|thirty|forty|fifty|sixty|hundred|thousand)\b", re.I)


def unit_cue(prefix):
    """The prefix up to a unit announced before the ask ("..., in watts, | how much power ..."), or None. Once the numbers
    are given, the unit nearly fixes what can be asked: on 35 past tossups cut right there, with >= 2 numbers already
    heard, the solve was right 23 of the 25 times it gave an answer, a median 4 s before the question ended."""
    found = None
    for m in _CUE.finditer(prefix):
        if len(_NUM.findall(re.sub(r"(?i)^.*?short answer( question)?", "", prefix[:m.start()]))) >= 2:
            found = m
    return prefix[:found.end()] if found else None


def anticipate_fast_confirm(prefix, category, n=3, force=False, haiku=True):
    """Live EARLY-BUZZ signal. Sonnet lean + an INDEPENDENT Haiku vote, in parallel.
    -> (sonnet_answer, haiku_answer, 'recall'). The caller buzzes only when the two AGREE
    (the correctness signal that separates a premature guess from a settled one), so a buzz
    always carries an answer already in hand — deliverable instantly, no extra solve.
    Recall-only (no calculator): you buzz early on knowledge; a calc question is heard fully.
    Once MC choices are being read, both models answer with a letter instead (mc_fast).
    A canonical ordering (sequences.py: electronegativity, Mohs, ...) is answered exactly, instantly."""
    seq = sequences.solve_ordering(prefix)
    if seq is not None:
        return seq, seq, "seq"
    if is_mc(prefix) and _MC_OPT.search(prefix):
        with ThreadPoolExecutor(max_workers=2) as ex:
            fs = ex.submit(mc_fast, prefix, category)
            fk = ex.submit(mc_fast, prefix, category, FAST)
            return fs.result(), fk.result(), "mc"
    with ThreadPoolExecutor(max_workers=2) as ex:
        fs = ex.submit(lambda: _vote(anticipate_sa(prefix, category, n=n, model=GUESS, force=force)))   # Opus
        fk = ex.submit(lambda: _vote(anticipate_sa(prefix, category, n=n, model=FAST)) if haiku else "UNKNOWN")
        sonnet, haiku = fs.result(), fk.result()
    resolved, is_excl = resolve_exclusion(sonnet, prefix)
    if not is_excl and (_list_prior_guess(resolved, prefix) or _parrots_stem(resolved, prefix)):
        resolved = "UNKNOWN"
    return resolved, haiku, "recall"


import math
from fractions import Fraction

# whitelisted namespace for executing model-written calculation code (no builtins)
_SAFE = {"Fraction": Fraction, "math": math, "sqrt": math.sqrt, "pi": math.pi,
         "e": math.e, "log": math.log, "log2": math.log2, "log10": math.log10,
         "exp": math.exp, "factorial": math.factorial, "comb": math.comb,
         "perm": math.perm, "sin": math.sin, "cos": math.cos, "tan": math.tan,
         "radians": math.radians, "degrees": math.degrees, "gcd": math.gcd,
         "abs": abs, "round": round, "sum": sum, "min": min, "max": max,
         "pow": pow, "range": range, "len": len, "int": int, "float": float}


def _fmt(a):
    if isinstance(a, Fraction):
        return str(a.numerator) if a.denominator == 1 else f"{a.numerator}/{a.denominator}"
    if isinstance(a, float):
        return str(int(a)) if a == int(a) else f"{a:.4g}"
    if isinstance(a, (tuple, list)):  # e.g. coordinates -> "(-2, 1)" not raw Fraction reprs
        return "(" + ", ".join(_fmt(x) for x in a) + ")"
    return str(a)


_ALLOWED_MODS = {"math", "fractions", "itertools", "statistics", "cmath", "decimal"}


def _safe_import(name, *a, **k):
    if name.split(".")[0] in _ALLOWED_MODS:
        return __import__(name, *a, **k)
    raise ImportError(name)


def _calc(code):
    # ponytail: sandbox = restricted builtins (only safe math imports) + whitelist ns
    safe_builtins = {"__import__": _safe_import, "print": lambda *a, **k: None,
                     "range": range, "len": len, "int": int, "float": float,
                     "abs": abs, "round": round, "sum": sum, "min": min, "max": max,
                     "pow": pow, "enumerate": enumerate, "list": list, "map": map,
                     "zip": zip, "sorted": sorted, "set": set, "dict": dict, "tuple": tuple,
                     # string/number helpers model-written code commonly uses (e.g. base
                     # conversion via str()/reversed(), digit tests via str(n))
                     "str": str, "reversed": reversed, "divmod": divmod, "bool": bool,
                     "all": all, "any": any, "filter": filter, "bin": bin, "hex": hex,
                     "oct": oct, "chr": chr, "ord": ord, "format": format, "frozenset": frozenset}
    ns = {"__builtins__": safe_builtins}
    ns.update(_SAFE)
    exec(code, ns)
    return ns.get("answer")


def solve(prefix, category, use_opus=False, anticipate=False):
    """If `prefix` is a computational question with all numbers present, COMPUTE the
    answer (model writes Python -> we execute it). Returns a formatted answer, or None
    if it's not computational / numbers missing / code failed.

    use_opus routes the setup to Opus for harder reasoning; the calculator does the
    arithmetic either way so the answer is exact, not eyeballed.
    """
    model = "claude-opus-4-8" if use_opus else MODEL
    r = _call(
        "You solve National Science Bowl computational questions by writing Python. "
        f"Category: {category}.",
        f"Question (may be cut off mid-reading):\n\"{prefix}\"\n\n"
        "If this is a COMPUTATIONAL question AND every number needed is already present "
        "(numbers may be mangled like '2/3'->'23' — reconstruct sensible fractions if "
        "obvious), write Python that assigns the result to `answer`, using "
        "fractions.Fraction for exact ratios. Output ONLY a ```python code block. "
        "If it is not computational, or required numbers are missing/ambiguous, output "
        "exactly NOTCOMPUTABLE."
        + (" If it is cut off BEFORE saying what to compute but the givens make the asked quantity "
           "obvious (e.g. a mass and the forces on it -> its acceleration), compute that quantity — "
           "players buzz there." if anticipate else ""),
        max_tokens=500, temperature=0.0, model=model,
    )
    if "NOTCOMPUTABLE" in r.upper():
        return None
    m = re.search(r"```(?:python)?\s*(.*?)```", r, re.DOTALL)
    code = m.group(1) if m else r
    try:
        a = _calc(code)
    except Exception:
        return None
    return _fmt(a) if a is not None else None


def anticipate_sa_verbose(prefix, category):
    """Same anticipation, but capture the reasoning too (for walkthroughs).
    -> (reasoning_sentence, terse_answer)."""
    raw = _call(
        META_SA.format(category=category),
        f"This SHORT-ANSWER question is cut off mid-reading:\n\"{prefix}...\"\n\n"
        "Reason BRIEFLY (evaluate each item in a few words if it's a list), reconsidering if "
        "your first instinct is wrong, THEN on the FINAL line write exactly: "
        "ANSWER: <a terse answer, or UNKNOWN>. Always leave room to write the ANSWER line; "
        "it must reflect your final reasoning, not a first guess.",
        max_tokens=450, temperature=0.7,
    )
    if "ANSWER:" in raw.upper():
        idx = raw.upper().rindex("ANSWER:")     # LAST ANSWER: = the model's final, post-reasoning answer
        ans = _clean_answer(raw[idx + 7:].split("\n")[0])
        reasoning = raw[:idx].strip() or raw[idx + 7:].strip()
        resolved, is_excl = resolve_exclusion(ans, prefix)
        if is_excl:  # "all except X" -> grounded exclusion, bypass the blind guard
            return reasoning, resolved
        if _list_prior_guess(resolved, prefix) or _parrots_stem(resolved, prefix):
            return reasoning, "UNKNOWN"
        return reasoning, resolved
    return raw.strip(), "UNKNOWN"  # no clean ANSWER line -> don't leak reasoning as answer


def _vote(cands):
    """Majority vote over terse answers (gut self-consistency). Reasoning can derail
    the model off an answer its gut knows; voting recovers it (brachistochrone: 7/8)."""
    counts, rep = Counter(), {}
    for a in cands:
        if a.upper() == "UNKNOWN":
            continue
        k = _norm(a)
        counts[k] += 1
        rep.setdefault(k, a)
    return rep[counts.most_common(1)[0][0]] if counts else "UNKNOWN"


_NUMWORD = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}

# spelled-out numbers/ordinals that signal a computational stem even with no digit chars
_NUMBER_WORDS = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
    r"sixty|seventy|eighty|ninety|hundred|thousand|million|billion|half|third|fourth|"
    r"fifth|sixth|seventh|eighth|ninth|tenth|first|second|dozen)\b", re.I)


def _parrots_stem(ans, prefix):
    """The answer to a toss-up is almost never a phrase read VERBATIM in the question. If
    the guess is a multi-word phrase already present in the stem, it's parroting — e.g.
    guessing 'cytotoxic T cells' off 'Granzyme B, secreted by cytotoxic T cells, activates
    ...'. Reject it. (Single words can legitimately recur, so only guard phrases.)"""
    bare = lambda x: " ".join(re.sub(r"[^\w\s]", " ", (x or "").lower()).split())   # "Mid-Atlantic" == "Mid Atlantic"
    a = bare(ans)
    if not a or a == "unknown" or len(a.split()) < 2:
        return False
    p = bare(prefix)
    # also a guess that COMPLETES the phrase being read ("...plotted on the eightfold" -> "Eightfold Way"): held out,
    # 11 such guesses, 0 right; a live rehearsal buzzed one at Jev 0.82 (-4)
    return a in p or a.split()[0] == p.split()[-1]


def _list_prior_guess(ans, prefix):
    """True if `ans` is a numbered-list answer the model CAN'T actually know yet:
    a bare index-list (e.g. '1, 2, 3', '2, 3') or 'none'/0 whose referenced items
    aren't revealed in the stem so far. This is the blind format-prior — buzzing
    '1, 2, 3' just because the question says "identify all of the following", before
    seeing what 1/2/3 even are. Gated on the list cue ("following") so real numeric
    recall answers ("22 digits") are never touched."""
    a = (ans or "").strip().lower()
    if not re.fullmatch(r"\d+(\s*,\s*\d+)*", a):
        return False
    low = prefix.lower()
    if "following" not in low:                       # not a numbered-list question
        return False
    # items revealed so far — written '1)'/'1.' AND spoken 'One, ...'/'Two, ...' (read aloud,
    # transcribed as words, not digits). Without the spoken form this guard wrongly blanked
    # correct answers on fully-read list questions.
    markers = set(re.findall(r"(\d+)[).]", prefix))
    _w2n = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}
    for w in re.findall(r"\b(one|two|three|four|five|six)\b\s*[,.]", low):
        markers.add(_w2n[w])
    nums = [n for n in re.findall(r"\d+", a) if n != "0"]
    if not nums:                                     # '0' = none-of-them: need the WHOLE list
        m = re.search(r"following\s+(\w+)", low)
        g = m.group(1) if m else ""
        want = _NUMWORD.get(g) or (int(g) if g.isdigit() else None)
        return want is None or len(markers) < want
    return any(n not in markers for n in nums)       # references an item not yet shown


def _is_list_q(prefix):
    """A numbered-list (order/identify-all/rank) question — always answered by RECALL
    as indices, never the calculator (which would return raw values or a list repr).
    Strip parenthesized groups first so coordinates/functions like 'A(4, 6)' or 'a(1)'
    don't read as list markers '6)'/'1)'."""
    stripped = re.sub(r"\([^)]*\)", " ", prefix)
    return bool(re.search(r"\d\)", stripped)) or any(
        w in prefix.lower() for w in ("identify all", "order the", "rank the"))


def _declared_count(prefix):
    m = re.search(r"following\s+(\w+|\d+)", prefix.lower())
    if not m:
        return None
    w = m.group(1)
    return _NUMWORD.get(w) or (int(w) if w.isdigit() else None)


def _list_items(prefix):
    """{index: item text lowercased} parsed from 'N) ...' in the stem so far."""
    return {int(i): t.strip().lower()
            for i, t in re.findall(r"(\d+)\)\s*([^;:\n]+?)(?=\s*\d+\)|[;:\n]|$)", prefix)}


def resolve_exclusion(ans, prefix):
    """Convert an EXCLUSION answer ('all except olfaction', 'all but 2', 'none except 3')
    into an index list, using the declared item count + the numbered items heard so far.
    This is how you answer a multi-select before all items are read — you only need the
    exception, since every other item satisfies the general rule. Returns (indices_str,
    True) when it resolves an exclusion, else (ans, False)."""
    a = (ans or "").strip().lower().rstrip(".")
    m = re.match(r"^(all|none)\s+(?:but|except|besides|other than)\s+(.+)$", a)
    if not m:
        return ans, False
    base, exc = m.group(1), m.group(2)
    declared = _declared_count(prefix)
    items = _list_items(prefix)
    if not declared:
        declared = max(items) if items else None
    if not declared:
        return ans, False
    excluded = set()
    for tok in re.split(r"\s*(?:,|and)\s*", exc):
        tok = tok.strip().strip(".").strip()
        if tok.isdigit():
            excluded.add(int(tok))
        else:
            for idx, name in items.items():
                if tok and (tok in name or name in tok):
                    excluded.add(idx)
    if not excluded:
        return ans, False  # couldn't identify the exception -> don't fabricate
    if base == "all":
        result = [i for i in range(1, declared + 1) if i not in excluded]
    else:  # "none except X" -> only the named ones qualify
        result = sorted(excluded)
    return (", ".join(map(str, result)) if result else "0"), True


def anticipate_best(prefix, category, n=3):
    """Router: numbers present -> COMPUTE (calculator, exact); else recall via
    majority-voted gut answers. -> (answer, mode='calc'|'recall'). The calculator
    returns None until enough numbers are present, so it waits for the operative ones."""
    seq = sequences.solve_ordering(prefix)  # deterministic canonical-sequence ordering
    if seq is not None:
        return seq, "seq"
    # Try the calculator when the stem carries a number. Digits gate every category; for
    # MATH also accept spelled-out numbers ("two x plus five", "the fifth power") — many math
    # stems have no digit chars at all. Kept MATH-only so recall categories don't eat a solve
    # call (and Opus retry) on every stem that merely says "three".
    has_number = any(ch.isdigit() for ch in prefix) or (
        category == "MATH" and bool(_NUMBER_WORDS.search(prefix)))
    if not _is_list_q(prefix) and has_number:
        v = solve(prefix, category)
        if v is None:  # Sonnet declined/failed the setup — retry with a stronger solver
            v = solve(prefix, category, use_opus=True)  # before falling back to a recall guess
        if v is not None:
            return v, "calc"
    ans = _vote(anticipate_sa(prefix, category, n=n))
    resolved, is_excl = resolve_exclusion(ans, prefix)
    if is_excl:
        return resolved, "recall"  # grounded exclusion ("all except X") -> bypass blind guard
    if _list_prior_guess(resolved, prefix) or _parrots_stem(resolved, prefix):
        resolved = "UNKNOWN"
    return resolved, "recall"


def stream_answer(prefix, category):
    """Stream the verbose call. Yields ('answer', str) as soon as the ANSWER: line
    is complete (~0.4s), then ('reasoning', str) when the stream finishes (~1.5s).
    This cuts effective latency from 1.5s to 0.4s — ~1 word instead of ~4."""
    system = META_SA.format(category=category)
    user = (
        f"This SHORT-ANSWER question is cut off mid-reading:\n\"{prefix}...\"\n\n"
        "FIRST line, exactly: ANSWER: <a terse answer, or UNKNOWN>\n"
        "SECOND line: one short sentence explaining your reasoning."
    )
    buf = ""
    answer_sent = False
    with _get_client().messages.stream(
        model=MODEL,
        max_tokens=120,
        temperature=0.7,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
    ) as stream:
        for chunk in stream.text_stream:
            buf += chunk
            if not answer_sent and "ANSWER:" in buf.upper():
                after = buf[buf.upper().index("ANSWER:") + 7:]
                if "\n" in after:
                    answer_sent = True
                    yield "answer", _clean_answer(after.split("\n")[0])
    # full buffer — extract reasoning from second line
    if "ANSWER:" in buf.upper():
        after = buf[buf.upper().index("ANSWER:") + 7:]
        parts = after.split("\n", 1)
        reasoning = parts[1].strip() if len(parts) > 1 else ""
    else:
        reasoning = ""
    if not answer_sent:
        yield "answer", _clean_answer(buf)
    yield "reasoning", reasoning


def judge(pred, gold, local=True):
    """Semantic correctness for short answer (synonyms/equivalent forms count).
    Tries the homelab model first (offline label gen); local=False forces Haiku
    (the live server path is latency-critical)."""
    if not pred or pred.upper() == "UNKNOWN":
        return False
    if _norm(pred) == _norm(gold):
        return True
    # rescue pdftotext-mangled fractions: gold "4/5" was scanned as "45"
    dp, dg = re.sub(r"\D", "", pred), re.sub(r"\D", "", gold)
    if dp and dp == dg and (("/" in pred) != ("/" in gold)):
        return True
    system = ("You judge National Science Bowl short answers. Equivalent forms, synonyms, "
              "and correct values (any units) count as correct; be reasonably lenient.")
    user = f"Expected answer: {gold}\nContestant said: {pred}\n\nIs it correct? YES or NO."
    if local:
        r = (_local(system, user, max_tokens=4) or "").strip().strip(".!").upper()
        if r in ("YES", "NO"):
            return r == "YES"
    r = _call(system, user, max_tokens=4, temperature=0.0, model=FAST)
    return r.strip().upper().startswith("Y")


def blind(options, category, n=5, model=None):
    """Control arm: guess from the options + category with NO stem at all.

    Measures the pure MC option-prior. If anticipation only matches this, the stem
    added nothing — the bot is just exploiting test-taking priors, not anticipating.
    Pass the SAME model used for the stem-guess so the control is fair. Returns n letters.
    """
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))

    def one(_):
        letter = _call(
            "You are guessing a multiple-choice answer with NO question, only options.",
            f"Category: {category}. Options:\n{opts}\n\nYou have NOT heard the "
            "question. Guess the most likely correct option. Reply ONLY W/X/Y/Z.",
            max_tokens=16, temperature=0.8, model=model or FAST,
        ).upper()
        return letter[0] if letter and letter[0] in LETTERS else "NONE"

    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(one, range(n)))


def guess(prefix, options, category, n=5):
    """The GUESSER (System 2): which letter, from a partial stem + known options."""
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    system = META.format(category=category)

    def one(_):
        letter = _call(
            system,
            f"Question stem so far:\n{prefix}\n\nOptions:\n{opts}\n\n"
            "Which option is correct? Reply with ONLY W, X, Y, Z, or NONE.",
            max_tokens=5, temperature=0.7,
        ).upper()
        return letter[0] if letter and letter[0] in LETTERS else "NONE"

    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(one, range(n)))


def _once(m, system, user, max_tokens, temperature):
    kw = dict(
        model=m, max_tokens=max_tokens,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
    )
    if not m.startswith("claude-opus-4-8"):  # opus 4.8 deprecates temperature
        kw["temperature"] = temperature
    return _get_client().messages.create(**kw)


def _text(msg):
    for b in msg.content:  # skip non-text blocks; tolerate empty content
        if getattr(b, "type", None) == "text":
            return b.text.strip()
    return ""


def _local(system, user, max_tokens):
    """One call to the homelab Ollama model. Never raises: None when disabled or on
    any failure, so the caller falls through to its cloud path."""
    if not OLLAMA_URL:
        return None
    # Ollama silently truncates past num_ctx; ~3 chars/token is conservative.
    if (len(system) + len(user)) // 3 + max_tokens > OLLAMA_NUM_CTX:
        return None
    body = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False, "think": False, "keep_alive": "24h",
        "options": {"temperature": 0, "num_ctx": OLLAMA_NUM_CTX, "num_predict": max_tokens},
    }
    req = urllib.request.Request(
        OLLAMA_URL.rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as resp:
            return (json.load(resp).get("message") or {}).get("content") or None
    except Exception:
        return None


def _call(system, user, max_tokens, temperature, model=None):
    m = model or MODEL
    msg = _once(m, system, user, max_tokens, temperature)
    # Sonnet over-refuses benign science (pathogens, toxins) with stop_reason=refusal
    # and empty content. Haiku refuses far less — fall back so we don't silently abstain.
    if (msg.stop_reason == "refusal" or not _text(msg)) and m != FAST:
        msg = _once(FAST, system, user, max_tokens, temperature)
    return _text(msg)


def _predict_then_locate(stem, options, category):
    """One sample: answer the stem blind, then map to a letter (or NONE)."""
    system = META.format(category=category)
    phrase = _call(
        system,
        f"Question stem (options NOT yet revealed):\n{stem}\n\n"
        "Answer the question in a few words. If it requires a calculation you cannot "
        "do yet, or you cannot answer without seeing the options, reply NEEDOPTIONS.",
        max_tokens=30, temperature=0.8,
    )
    if "NEEDOPTIONS" in phrase.upper():
        return "NONE"
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    letter = _call(
        system,
        f"Question: {stem}\n\nOptions:\n{opts}\n\nYour intended answer: {phrase}\n\n"
        "Which option letter matches your answer? Reply with ONLY W, X, Y, Z, or NONE.",
        max_tokens=16, temperature=0.0,
    ).upper()
    return letter[0] if letter and letter[0] in LETTERS else "NONE"


def predict_letters(stem, options, category, n=5):
    """-> list of n letters (each in W/X/Y/Z or 'NONE')."""
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(
            lambda _: _predict_then_locate(stem, options, category), range(n)))


def consensus(letters):
    """-> (modal_letter or None, confidence). NONE votes count against confidence."""
    counts = Counter(x for x in letters if x != "NONE")
    if not counts:
        return None, 0.0
    letter, k = counts.most_common(1)[0]
    return letter, k / len(letters)


def consensus_debiased(letters, stem=None, options=None):
    """Like consensus() but blends the votes with the empirical, stem-adjusted MC letter
    prior (X/Y inflated; negation->Y/Z; closest-to->X/Y; largest-numeric down). Unanimous
    votes still win; split votes get broken by the prior. -> (letter or None, confidence)."""
    import mc_prior
    if not any(l in LETTERS for l in letters):
        return None, 0.0
    return mc_prior.debias(letters, stem or "", options)


if __name__ == "__main__":
    ls = predict_letters(
        "What is the powerhouse of the cell?",
        ["Nucleus", "Mitochondrion", "Ribosome", "Golgi apparatus"],
        "BIOLOGY", n=5,
    )
    letter, conf = consensus(ls)
    print(f"letters={ls} -> {letter} @ {conf}")
    assert letter == "X", f"expected X (Mitochondrion), got {letter}"
    print("ok")
