"""The live tossup player: buzz first, answer after. Same rules as the simulations in vod_early.py and vod_lists.py, which import their features and rules from here.
Two streams (Sonnet 5.6 thinking; quick = Opus 5 with thinking off, 0.46 s) check the transcript every STEP seconds. Whichever comes first buzzes:
  sure       a check comes back sure enough (92%) and the words have asked something: answer with it
  early      the local model says a buzz now will have the right answer inside the window
  last item  one word into the last item of an "identify all" or ordering question
  pattern    multiple choice: once the first choice shows how they are worded, the right one said that way ("positive, positive"), 93% sure (server: ASK_FORM)
  heard choice   the answer is known in words and a choice that says it has just been read: buzz with its letter, no model call
  end        choice Z started, a "?" and 0.4 s of quiet, or 1.5 s of silence
Multiple choice: an answer in words must be the choice word for word (rule 3-3), so it never buzzes by its own certainty.
After a buzz the newest check inside the window is the answer.
  python3 player.py export     player_train.npz from the recorded tossups (needs ~/data/lebot)
  python3 player.py [window]   self-check: same decisions as vod_early.play on recorded games"""
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import os
import ears
import odds
import vod_bench as B
import vod_cuts as C
import vod_odds as O
from vod_dense import HEAD, MIN_WORDS, STEP

TRAIN = Path(__file__).parent / "player_train.npz"
BARS = {1.5: .88, 2.2: .88}      # answer window: early-buzz bar, picked in vod_mc.py
FORM = .93                        # multiple choice, first choice read: the right one said in the same pattern ("positive, positive") may buzz at this confidence
ONEWORD = .95                     # multiple choice: a one-word answer may buzz before the choices at this confidence
OVER = .60                        # early bar once a short-answer question ends in "?": nothing left to interrupt
SURE = {False: .92, True: .92}   # quick stream?: how sure one check must be to buzz on its own
MATCH = .6                       # how sure an answer in words must be for the heard-choice rule
PAUSE_VOICE = 1.2                 # silence in the sound itself before a pause counts as the end
RUN = .5                         # the reader finishes the word after a buzz

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
ASKS = re.compile(r"(?i)\b(what|which|who|how|where|when|identify|order|name|evaluate|find|rank)\b")
# stricter, for early buzzes: a question word that really asks, not "the process where DNA", "which can later"
REALLY = re.compile(r"(?i)(?:^|[.;:,?]\s*(?:and |then )?|\b(?:to|in|on|of|by|at|from|for|with|is|are|was|under|through|into|about|during|as|between|has|have|does|do)\s+)(?:what|which|whose|who|whom|how)\b(?!\s+(?:is|are|can|was|were|has|have|had|may|will|would)\s+(?:then|later|also|used|made|found|known|called)\b)|\bwhat\b|\bhow (?:many|much|long|far|fast)\b|\bwhich of\b|\b(?:identify|order|name|evaluate|find|rank|calculate|determine|give|arrange)\b")
# "wants to find out which two of his horses", "cannot time how long": told, not asked
_TOLD = re.compile(r"(?i)\b(?:find(?:ing)?(?: out)?|figures? out|determin\w+|knows?|time|measures?|decides?|sees?|learns?|wonders?|remembers?|tells?|calculates?|not sure|unsure)\s+(?:which|what|how|who|whose)\b|\b(?:wants?|tries|trying|needs?|decides?|able|asked|hopes?|attempts?|order|used|uses) to (?:find|identify|name|rank|order|evaluate|calculate|determine|give|arrange)\b|\bin order\b|\bthe order\b")
_ASIDE = re.compile(r"(?i),\s*(?:and |but )?wh(?:ich|o|ose)(?:\s*$|\s+(?:is|are|was|were|has|have|had|can|could|may|might|will|would|does|do|did|then|also|often|usually|typically|[a-z]+s)\b(?! of\b))")        # "the production of H2, which ..."
really = lambda x: bool(REALLY.search(_ASIDE.sub(" ", _TOLD.sub(" ", HEAD.sub("", x)))))
LIST = re.compile(r"(?i)\b(identify all|identify which|(?:order|rank|arrange)\b.{0,40}\bfollowing)")
COUNT = {"two": 2, "three": 3, "four": 4, "five": 5, "2": 2, "3": 3, "4": 4, "5": 5}
SAY = {1: "one|1", 2: "two|2", 3: "three|3", 4: "four|4", 5: "five|5"}


def last_item(txt):
    """-> words heard since the last item's number (0 = only the number so far), or None if it has not started"""
    m = LIST.search(txt)
    if not m:
        return None
    c = re.search(r"(?i)following\s+(two|three|four|five|[2-5])\b", txt[m.start():])
    n, at = COUNT[c[1].lower()] if c else 3, m.start() + (c.end() if c else 0)
    for i in range(1, n + 1):              # the numbers must come in order: "one, ... two, ... three, ..."
        k = re.compile(rf"(?i)(?:^|[\s.,;:?])(?:{SAY[i]})[).,:]?(?=\s|$)").search(txt, at)
        if not k:
            return None
        at = k.end()
    return len(re.findall(r"\w+", txt[at:]))


letter = lambda a: (m := re.match(r"\(?([WXYZ])\)?(?:$|[\s,.:)-])", str(a).strip())) and m[1]      # "Z, 4.0" -> "Z"
SMALL = set("a an the of in to by for with and or is are it its at on from as that be".split())
NUM = dict(zip("zero one two three four five six seven eight nine ten eleven twelve".split(), "0 1 2 3 4 5 6 7 8 9 10 11 12".split()))


def _stems(s):
    s = re.sub(r"\(.*?\)", " ", s.lower())
    return {NUM.get(w, w if re.search(r"\d", w) else w[:6]) for w in re.findall(r"\d+(?:\.\d+)?|[a-z]+", s) if w not in SMALL}


def named_choice(answer, txt):
    """the answer is known in words and the choices are being read: the letter of a choice that says it, as soon as it is heard; else None. No model call."""
    want = _stems(re.split(r"[;:,] |, i\.e", answer)[0])
    if not want or not B.is_mc(txt):
        return None
    at = [C.choice_at(txt, k) for k in range(4)]
    for k, a in enumerate(at):
        if a is None:
            return None
        seg = txt[a:at[k + 1]] if k < 3 and at[k + 1] else txt[a:]
        cut = re.sub(r"(?i)[\s.,;:](x|y|why|z|c)[,.:)]?\s*\S?$", "", seg)            # the next choice's letter
        said, whole = _stems(cut), cut != seg or seg.rstrip().endswith(".")         # whole: this choice has been read to its end
        both = len(want & said)
        if both and (whole and both == len(said) and both >= .3 * len(want)) or both and both >= .6 * len(want) and both >= .6 * len(said):
            return "WXYZ"[k]
    return None


def over(txt):
    """the words end in the question mark of a short-answer question"""
    return O.started(txt) and B.ends_question(txt) and len(txt.split()) >= 10 and not (UNREAD.search(txt) and last_item(txt) is None)


UNREAD = re.compile(r"(?i)following (?:two|three|four|five|[2-5])\b")       # "... the following three isomers?": the items are still to come


def pause(txt, short=1.5):
    """how long a silence means the question is over: longer while choices are still to come, or when nothing has been asked yet ("The gold lab at UC Berkeley ...")"""
    if B.is_mc(txt) and C.choice_at(txt, 0) is not None and C.choice_at(txt, 2) is None:
        return 8.0                                      # only W or X so far: the reader is not done, or the connection hangs
    return 3.0 if (C.choice_at(txt, 3) is None if B.is_mc(txt) else not really(txt)) else short       # also before W: the transcriber may have missed it


MEM = ears.Hints() if os.environ.get("MEM", "0") == "1" else None


_START = re.compile(r"(?i)\b(?:biology|chemistry|physics|math(?:ematics)?|energy|earth(?: and| &)? space(?: science)?|general science|computer science|astronomy)\W+(?:short answer|multiple choice)\b")
_NAMED = re.compile(r"(?i)\b(?:(?:le|lee|la|the|li|ro)[ -]?bots?|bots?|liba|lebeau|lebo|lebow|go ahead)\b")


_OPEN = re.compile(r"(?i)\btoss[ -]?(?:up|of)\b|\b(?:multiple|model|muscle) choice\b|\b(?:short|chart) answer|\b(?:biology|chemistry|physics|math|maths|energy|space|science|files|toss-up)\W+(?:[\w']+\W+){0,3}?(?:answer|answered|choice)\b"
                   r"|\bmaster\w*(?:'s)?\W+(?:short\W+)?(?:answer|dancer|dance)s?\b|\b(?:also|toss\w*)\W+(?:\w+teen|ten|eleven|twelve|twenty(?:\W?(?:one|two|three|four|five))?|\d\d?)\b")


_MISHEARD = ((re.compile(r"(?i)\bmaster\w*(?:'s)?\W+(?:short\W+)?(?:answer|dancer|dance)s?\b"), "math short answer"),
             (re.compile(r"(?i)\b(?:model|muscle) choice\b"), "multiple choice"),
             (re.compile(r"(?i)\b((?:biology|chemistry|physics|maths?|energy|space|science)\W+)(?:chart|should|food|showed|for) answer(?:ed)?\b"), r"\1short answer"))


def tidy(txt):
    """the format words as the transcriber mangles them: "physics model choice" was taken for a short answer, so LeBot buzzed before the choices"""
    for rx, to in _MISHEARD:
        txt = rx.sub(to, txt, count=1)
    return txt


def opening(txt):
    """where the question being read starts, or None while people are only talking: "toss-up", "physics, short answer" and what the transcriber makes of them. The last one counts"""
    at = None
    for m in _OPEN.finditer(txt):
        if at is None or m.start() - end > 40:
            at = m.start()
        end = m.end()
    return at


def from_head(txt):
    """drop chatter before "Biology, short answer": the microphone is already open while the reader says "correct, next one" """
    m = _START.search(txt)
    return txt[m.start():] if m else txt


def recognized(heard, txt):
    """has the reader called on LeBot since it buzzed? heard: the words at the buzz"""
    return bool(_NAMED.search(" ".join(txt.split()[len(heard.split()):])))


def verdict(words):
    """the reader's ruling in the first words after a silence: True, False, or None"""
    x = re.sub(r"[^a-z' ]", "", " ".join(words[:6]).lower())
    if re.search(r"\b(incorrect|wrong|(?:in|an|and|im|him|dim+|en|un|not) correct|not right)\b", x):         # "Dim correct" is how "incorrect" gets written now and then
        return False
    m = re.search(r"\b(?:(\S+) )?correct\b", x)
    if m:                                          # after any other word it could be a misheard "incorrect": leave it to the buttons
        return True if m[1] in (None, "is", "that's", "thats", "yes", "yep", "yeah", "are", "absolutely", "answer", "bot", "lebot", "correct") else None
    return True if re.search(r"\b(that's right|that is right)\b", x) else None


def finished(b):
    """had the reader finished when this buzz came? Otherwise it was an interrupt. b = Player.buzz or {why, heard}"""
    x = b["heard"].rstrip()
    if B.is_mc(x):                                  # a pause between choices is not the end
        return C.choice_at(x, 3) is not None and (b["why"] == "pause" or x.endswith("."))
    return b["why"] in ("question mark", "pause") or x.endswith("?") and not UNREAD.search(x) or x.endswith(".") and (last_item(x) or 0) >= 1


_LETTERS = re.search(r"Multiple choice: if choices are being read, answer with the letter W, X, Y or Z only.*?; if no choice", odds.ASK)[0]
ASK_FORM = odds.ASK.replace(_LETTERS, ("Multiple choice: if the right choice has been read, answer with its letter only (work out the right content from knowledge first). If it has not been read yet but the choices so far show the pattern they all follow (\"negative, negative\"; \"increases, decreases\"; "
 "\"3 to 1\"; a bare name or number), answer with the right choice in that same pattern, exactly as it will be read, no letter, no explanation; p is then the chance that a choice says exactly those words. If its wording can't be known, bet on the letter it will be; if no choice"))


def patterned(x):
    """multiple choice, the first choice has been read to its end and Y has not started: the pattern of the choices shows, so the thinking stream gets ASK_FORM"""
    a = (C.choice_at(x, 0) or (m := re.search(r"(?i)\?\s*w\s+\S", x)) and m.end() - 1) if B.is_mc(x) else None      # "...respectively? w negative negative."
    return a is not None and C.choice_at(x, 2) is None and bool(re.search(r"[.,;]\s*$|[.,;:?]\s*x\b", x[a:], re.I))


def first_item(x):
    """an "identify all" or ordering question, somewhere in its first item: the thinking stream may answer in words ("axial-equatorial, then ...", server: "think free")"""
    m = LIST.search(x)
    k = m and re.compile(rf"(?i)(?:^|[\s.,;:?])(?:{SAY[1]})[).,:]?\s+\S").search(x, m.end())
    return bool(k) and not re.search(rf"(?i)[\s.,;:?](?:{SAY[2]})\b", x[k.end() - 1:])


def blind(c):
    """numbers for list items nobody has heard yet"""
    return bool(c.get("form") and not B.is_mc(c["heard"]) and re.match(r"\W*(?:[1-5]\b|all\b|none\b)", str(c["a"]), re.I))


def one_way(a):
    """an answer that can only be read one way (one word or a number): safe to say before the choices, rule 3-3 wants them exactly as read"""
    a = re.sub(r"\s*\(.*?\)", "", str(a)).strip(" .")
    return not letter(a) and bool(re.fullmatch(r"[A-Za-z-]{3,}|[-+]?[\d.,/]+%?", a))


_root = lambda w: re.sub(r"(ies|es|s)$", "", w)


def as_choice(a, txt):
    """multiple choice, before the choices: the answer without the words the question has said already, when one word is left. "What type of galaxy" -> "elliptical", not "elliptical galaxy";
    that is how the choices are written (bank questions: 38 of 41 word for word at 90%, 35 without this)"""
    if letter(a) or not B.is_mc(txt) or C.choice_at(txt, 0) is not None:
        return a
    said = {_root(w) for w in re.findall(r"[a-z]+", re.split(r"(?i)\b(?:which|what)\b", txt)[-1].lower())} - {""}
    w = re.sub(r"(?i)^(?:the|an?)\s+", "", re.sub(r"\s*\(.*?\)", "", str(a)).strip(" .")).split()
    n = len(w)
    while n > 1 and _root(w[n - 1].lower()) in said:
        n -= 1
    n -= n > 1 and w[n - 1].lower() in ("of", "the")            # "first law of thermodynamics"
    return w[0] if n == 1 and one_way(w[0]) else a


def fits(c, txt):
    """multiple choice, only W read so far, the answer known in words from before: is it worded like W, so that it will be read just like that? "paralogous" after "W, orthologous" yes, a sentence no.
    Written questions: one word with W's ending 19 of 19 right word for word from 60% up, any one word or number 26 of 29 at 92%, another shape 4 of 54"""
    if letter(c["a"]) or C.choice_at(c["heard"], 0) is not None or not patterned(txt):
        return False
    w = re.sub(r"[\s.,;:?]*(?:\bx\b.*)?$", "", txt[C.choice_at(txt, 0) or len(txt):], flags=re.I | re.S).lower().split()
    a = re.sub(r"^(?:the|an?)\s+", "", re.sub(r"\s*\(.*?\)", "", str(c["a"])).strip(" .").lower()).split()
    if not w or not a or len(w) != len(a):
        return False
    marks = [set(re.findall(r"[/^*√]|(?<=\w)-", " ".join(z))) for z in (a, w)]          # 3/64 is no choice next to "2", "B-type" none next to "O"
    if marks[0] != marks[1] or not re.search(r"\w", a[0]) or a[-1].endswith("s") and a[-1][-4:-1] == w[-1][-3:]:          # nor "phyllosilicates" next to "sorosilicate"
        return False
    digit = [bool(re.search(r"\d", " ".join(z))) or z[0] in NUM for z in (a, w)]
    if len(a) == 1:
        return digit[0] == digit[1] and c["p"] >= (.75 if not digit[0] and len(a[0]) > 4 and a[0][-3:] == w[0][-3:] else SURE[False])
    return len(a) <= 3 and a[-1] == w[-1] and c["p"] >= .85                                        # "residual volume" after "W, tidal volume"


def memory(a, txt, ix=None):
    """how much the most similar old questions back this answer: (share, closest one with it, closest one at all)"""
    if not a:
        return [0, 0, 0]
    ix = ix or MEM
    cat, x, ans = next((c for p, c in B.CATS if re.search(p, " ".join(txt.split()[:6]), re.I)), None), HEAD.sub("", txt), str(a["a"])
    if (l := letter(ans)) and (i := C.choice_at(txt, "WXYZ".index(l))) is not None:      # the letter's words
        j = C.choice_at(txt, "WXYZ".index(l) + 1) if l != "Z" else None
        ans = txt[i:j if j and j > i else None][:80]
    n = ix.near(x, cat)
    return [*ix.agree(ans, x, cat), float(n[1][0]) if n else 0]


def feats(plan, txt, t):
    """what the early-buzz model sees at time t; plan = checks {t sent, lat, heard, a, p, quick} in sending order"""
    back = [c for c in plan if c["t"] + c["lat"] <= t]
    a = back[-1] if back else None
    q = HEAD.sub("", txt).strip()
    w, mc = q.split(), B.is_mc(txt)
    m = list(ASKS.finditer(q))
    same = 0
    for c in reversed(back):
        if norm(c["a"])[:12] != norm(a["a"])[:12]:
            break
        same += 1
    k, f = next((c for c in reversed(back) if not c.get("quick")), None), next((c for c in reversed(back) if c.get("quick")), None)
    choices = next((i for i in (3, 2, 1, 0) if mc and C.choice_at(txt, i) is not None), -1) + 1
    return [a["p"] if a else 0, max((c["p"] for c in back), default=0), same, back[-2]["p"] if len(back) > 1 else 0, len(back),
            t - a["t"] if a else 5, len(w), len(q[m[-1].start():].split()) if m else 0, len(m), txt.rstrip().endswith("?"), bool(mc), choices,
            bool(re.search(r"(?i)identify all|order the|rank", q)), len(re.findall(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b", q)),
            len(w) - len(HEAD.sub("", a["heard"]).split()) if a else len(w), bool(a and re.fullmatch(r"[WXYZ]", str(a["a"]).strip())),
            k["p"] if k else 0, f["p"] if f else 0, bool(k and f and norm(k["a"])[:12] == norm(f["a"])[:12])] + (memory(a, txt) if MEM else [])


class Early:
    """P(the answer is right inside the window | buzz now): logistic regression and boosted trees, averaged"""
    def __init__(self, X, y, w):
        self.m = [make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)).fit(X, y, logisticregression__sample_weight=w),
                  HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=120, min_samples_leaf=60, l2_regularization=5, random_state=0).fit(X, y, sample_weight=w)]

    def __call__(self, X):
        return np.mean([m.predict_proba(np.array(X, float))[:, 1] for m in self.m], 0)


READERS = [(1.0, 2.2), (1.0, 2.6), (1.0, 3.0), (1.5, 3.0)]      # (s the reader reads on after a buzz, s from the buzz to LeBot's answer): labels for these are in TRAIN


def reader(read, win):
    """the most generous trained reader this one is at least as slow as, or None: the default (.5, the window)"""
    return max((r for r in READERS if r[0] <= read + .1 and r[1] <= win + .1), default=None, key=lambda r: (r[1], r[0]))


def load(window, who=None):
    d = np.load(TRAIN)
    return Early(d["X"].astype(float), d[f"y{who[0]}_{who[1]}" if who else f"y{window}"], d["w"])


SURER = .1                        # the thinking stream's last answer beats a newer quick one when it is this much surer ...
AGE = 3.0                         # ... and at most this old


def newest(have):
    """the check to answer with, out of those back in time: the newest. But "5" from the quick stream must not replace "6, 92% sure" from the thinking one sent a moment before"""
    n = have[-1]
    k = next((c for c in reversed(have) if not c.get("quick")), None) if n.get("quick") else None
    return k if k and n["t"] - k["t"] <= AGE and k["p"] >= n["p"] + SURER else n


def agree(a, b):
    """two answers in words that say the same"""
    x, y = _stems(a), _stems(b)
    return bool(x and y) and (x <= y or y <= x)


HOLD = .84                                                       # learn_hold.py: right 88% of the time on held-out questions
HOLD_W = [[0.2094, 0.0729, 0.1518, 0.0306, -0.4094, 3.3395, 2.6799, -0.1239, 0.0034, -0.0213, 0.1515], -1.7814]


def hold_feats(slow, fast, words):
    """what the checks so far (oldest first) say about whether the answer will hold"""
    s, lo = slow[-1], lambda p: np.log(max(p, .01) / (1.01 - min(p, 1)))
    run = next((i for i, c in enumerate(reversed(slow)) if not agree(c["a"], s["a"])), len(slow))
    f = fast[-1] if fast else {"a": "", "p": 0}
    ag = bool(f["a"]) and agree(f["a"], s["a"])
    fr = next((i for i, c in enumerate(reversed(fast)) if not agree(c["a"], s["a"])), len(fast))
    return [lo(s["p"]), lo(min(c["p"] for c in slow[-run:][-4:])), min(run, 5), run >= 2, run >= 3, ag * f["p"], (not ag) * f["p"], ag, min(fr, 5),
            min(words, 60) / 20, len({c["a"].lower()[:8] for c in slow}) / 5]


def steady(plan, txt):
    """before anything is asked: will the answer hold? Any of: the thinking stream says the same three checks running at 85%, or at 80% with the quick one agreeing at 70%,
    or the learned number clears HOLD. Written questions: 59 buzzes, 88% right (29, 90% without the learned number). Not for choices or lists"""
    if B.is_mc(txt) or LIST.search(txt):
        return False
    slow, fast = ([c for c in plan if bool(c.get("quick")) == q] for q in (False, True))
    n = len(HEAD.sub("", txt).split())
    if not slow or n < MIN_WORDS:
        return False
    k = slow[-3:]
    if len(k) == 3 and all(agree(c["a"], k[-1]["a"]) for c in k):
        low = min(c["p"] for c in k)
        if low >= .85 or low >= .8 and fast and fast[-1]["p"] >= .7 and agree(fast[-1]["a"], k[-1]["a"]):
            return True
    w, b = HOLD_W
    return 1 / (1 + np.exp(-(np.dot(w, np.array(hold_feats(slow, fast, n), float)) + b))) >= HOLD


def both_sure(plan, txt):
    """strong opponent only: both streams give the same answer. Before the words ask anything one must be 95% sure, after that 70% and 80% are enough. Not for choices or lists"""
    k, f = (next((c for c in reversed(plan) if bool(c.get("quick")) == q), None) for q in (False, True))
    if not k or not f or B.is_mc(txt) or LIST.search(txt) or "UNKNOWN" in (k["a"].upper(), f["a"].upper()) or not agree(k["a"], f["a"]):
        return False
    lo, hi = sorted((k["p"], f["p"]))
    return hi >= .95 and lo >= .8 or really(txt) and hi >= .8 and lo >= .7


class Player:
    """One question. hear() / result() / tick() with the time in seconds; .buzz is set once it buzzes. No I/O, so recordings replay exactly."""
    def __init__(self, model, window=1.5, lists=True, strong=False, bar=None):
        self.strong, self.voice = strong, -9.0          # voice: when the reader was last heard talking (raw audio only); the transcript can lag a second behind
        self.model, self.window, self.bar, self.lists = model, window, bar or BARS[window], lists
        self.run = RUN                                  # how long after the buzz new words still count; the Discord game gives more: the reader is often still talking
        self.over, self.sure = min(OVER, self.bar), SURE if self.bar >= .75 else {q: self.bar + .1 for q in SURE}        # below 75 the models' own word counts for more too
        self.text, self.changed, self.plan, self.buzz = "", 0.0, [], None
        self.sent, self.seen, self.out = -9.0, "", {}          # out: checks in flight {id: time sent}

    def low(self, x):
        """may a lowered bar be used? Not on multiple choice before the first choice: the answer must be a letter or the choice word for word"""
        return not B.is_mc(x) or C.choice_at(x, 0) is not None

    def _buzz(self, t, why, c=None):
        self.buzz = {"t": t, "why": why, "sure": c, "heard": self.text}

    def hear(self, t, text):
        if text != self.text:
            self.text, self.changed = text, t
        if not self.buzz:
            self._decide(t)

    def _decide(self, t):
        x = self.text
        known = next((c for c in reversed(self.plan) if not letter(c["a"]) and c["p"] >= MATCH), None)
        if B.is_mc(x) and C.choice_at(x, 3) is not None:
            self._buzz(t, "choice Z")
        elif self.lists and (last_item(x) or 0) >= 1:
            self._buzz(t, "last item")
        elif known and (k := named_choice(known["a"], x)):
            self._buzz(t, "heard choice", {**known, "a": k})
        elif known and (c := next((c for c in reversed(self.plan) if not c["quick"]), known)) and fits(c, x):
            self._buzz(t, "worded like W", c)
        elif O.started(x) and really(x) and self.model([feats(self.plan, x, t)])[0] >= ((self.over if over(x) else self.bar) if self.low(x) else max(self.bar, BARS[self.window])):
            self._buzz(t, "early")
        elif O.started(x) and steady(self.plan, x):
            self._buzz(t, "steady")
        elif self.strong and O.started(x) and both_sure(self.plan, x):
            self._buzz(t, "both agree")

    def want(self, t):
        """the text to send to both streams now, or None"""
        x = self.text
        if x == self.seen or len(HEAD.sub("", x).split()) < MIN_WORDS:
            return None
        if self.buzz:
            due = not self.locked() and t <= self.buzz["t"] + self.run
        else:
            due = t - self.sent >= STEP or self.lists and last_item(x) is not None
        if due:
            self.sent, self.seen = t, x
            return x

    def result(self, t, c):
        """a check came back: c = {t sent, lat, heard, a, p, quick}"""
        c["a"] = as_choice(c["a"], c["heard"])
        self.plan.append(c)
        self.plan.sort(key=lambda c: (c["t"], not c["quick"]))      # sent together: the thinking answer counts as the later one
        if self.buzz:
            return
        if c["p"] >= (self.sure if self.low(c["heard"]) else SURE)[c["quick"]] and not blind(c) and (letter(c["a"]) or not B.is_mc(c["heard"]) or c["p"] >= ONEWORD and one_way(c["a"]) or c.get("form") and c["p"] >= FORM) and really(c["heard"]):
            self._buzz(t, "sure", c if c["p"] >= SURE[c["quick"]] else None)        # a hunch (low bar) may still be replaced
        else:
            self._decide(t)

    def chatter(self):
        """the thinking stream sees no question in the words: people are talking between questions (the quick one still says "W, 25%")"""
        last = next((c for c in reversed(self.plan) if not c["quick"]), None)
        return bool(last and last["p"] <= .05)

    def tick(self, t):
        x = self.text
        if self.buzz or not x or self.chatter():
            return
        if over(x) and t - self.changed >= O.QUIET_S:
            self._buzz(t, "question mark")
        elif O.started(x) and t - self.changed >= pause(x) and t - self.voice >= PAUSE_VOICE:
            self._buzz(t, "pause")

    def locked(self):
        """the sure answer it buzzed with, unless the reader has said three more words since ("sine of fifteen degrees" ... "times the cosine of fifteen")"""
        c = self.buzz["sure"]
        more = len(self.text.split()) - len(self.buzz["heard"].split())
        return c if c and (self.run <= RUN or letter(c["a"]) or more < 3) else None

    def answer(self, t, slack=.1):
        """after the buzz: the check to answer with, once nothing newer can make it into the window; else None"""
        if self.locked():
            return self.locked()
        have = [c for c in self.plan if c["t"] <= self.buzz["t"] + self.run and c["a"].upper() != "UNKNOWN"]
        if have and B.is_mc(self.text) and not (letter(newest(have)["a"]) or one_way(newest(have)["a"]) or have[-1].get("form")) and (self.buzz["why"] == "pause" or len(newest(have)["a"].split()) > 4):
            have = [c for c in have if letter(c["a"])] or have           # no choice is a free sentence: a letter has a chance
        late = t >= self.buzz["t"] + self.window - slack
        busy = t < self.buzz["t"] + self.run or any(s > (have[-1]["t"] if have else -1) or s == have[-1]["t"] and have[-1]["quick"] for s in self.out.values())
        return newest(have) if have and (late or not busy) else None


def export():
    sys.argv = ["x", "1.5", ".5"]
    import vod_early as E
    assert E.FAST == "ot", "train on the streams the server runs"
    items, out = E.text_sets() + [x for v in E.FOUR for x in E.match(v).values()], {}
    for w in BARS:
        E.WIN = w
        out["X"], out[f"y{w}"], out["w"] = E.rows(items)
    for E.RUN, E.WIN in READERS:
        out[f"y{E.RUN}_{E.WIN}"] = E.rows(items)[1]
    np.savez_compressed(TRAIN, **{**out, "X": out["X"].astype(np.float32)})
    print(len(items), "tossups,", len(out["X"]), "moments,", TRAIN.stat().st_size // 1024, "KB")


def replay(plan, heard, model, window, lists=False):
    """recorded transcript + recorded checks through Player -> (buzz time, why)"""
    p = Player(model, window, lists)
    ev = sorted([(h[0], 0, h[1]) for h in heard] + [(c["t"] + c["lat"], 1, {**c, "quick": bool(c.get("quick"))}) for c in plan], key=lambda e: e[:2])
    end = ev[-1][0] + 3
    for i, (t, kind, x) in enumerate(ev):
        p.hear(t, x) if kind == 0 else p.result(t, x)
        nxt = ev[i + 1][0] if i + 1 < len(ev) else end
        while not p.buzz and t + .01 < nxt:
            t += .01; p.tick(t)
        if p.buzz:
            return p.buzz["t"], p.buzz["why"]
    return None, "never"


def check():
    T = "Physics short answer. Identify all of the following three types of scattering that are elastic. One, Rayleigh. Two, Raman."
    assert last_item(T) is None and last_item(T + " Three") == 0 and last_item(T + " Three, Compton.") == 1
    assert last_item("Biology, short answer. Order the following three compounds by point: 1) A one; 2) B; 3) C d") == 2
    assert last_item("Math, short answer. What are three of the one, two, three") is None
    M = "Biology, multiple choice. What kind of selection is this? W, stabilizing. X, directional"
    assert named_choice("Directional selection", M) is None and named_choice("Directional selection", M + ". Y") == "X"
    assert named_choice("directional", M) == "X" and named_choice("directional", M[:-12]) is None and named_choice("disruptive", M) is None
    assert named_choice("11 m/s", "Physics, multiple choice. Speed? W, 1. X, 11. Y") == "X" and named_choice("11", "Physics, multiple choice. Speed? W, 1. X, 11. Y") == "X"
    p = Player(lambda X: [0.0])
    p.hear(1, T); assert p.want(1) == T and p.want(1.1) is None and not p.buzz
    p.out = {1: 1, 2: 1}
    p.hear(1.8, T + " Three, Compton"); assert p.buzz["why"] == "last item" and p.want(1.8) and p.answer(2) is None
    p.out = {3: 1.8, 4: 1.8}
    p.result(2.4, {"t": 1.8, "lat": .6, "heard": T, "a": "1", "p": .5, "quick": True}); p.out = {4: 1.8}
    assert p.answer(2.5) is None and p.answer(3.25)["a"] == "1"            # waits for the thinking stream until the window closes
    p.result(2.8, {"t": 1.8, "lat": 1, "heard": T, "a": "1, 3", "p": .5, "quick": False}); p.out = {}
    assert p.answer(2.85)["a"] == "1, 3"
    p = Player(lambda X: [0.0])
    for i, (h, buzz) in enumerate((("Chemistry, short answer. Ketones and amines react, expelling a water", False), ("Chemistry, short answer. Ketones and amines react, expelling a water molecule in what", True))):
        p.hear(i, h); p.result(i + .5, {"t": i, "lat": .5, "heard": h, "a": "Water", "p": .97, "quick": True}); assert bool(p.buzz) == buzz
    p = Player(lambda X: [0.0])
    p.hear(0, "Physics, multiple choice. Which of the following is heavier than the proton? W, muon. X"); p.tick(2); assert not p.buzz
    p.tick(3.1); assert not p.buzz; p.tick(8.1); assert p.buzz["why"] == "pause"
    assert reader(.5, 1.5) is None and reader(1.0, 2.55) == (1.0, 2.6) and reader(.3, 9) is None and reader(2, 2.3) == (1.0, 2.2) and reader(9, 9) == (1.5, 3.0)
    print("rules ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export(); sys.exit()
    check()
    assert from_head("Correct. Next one, Earth and space, multiple choice. Which") == "Earth and space, multiple choice. Which" and from_head("What is chemistry") == "What is chemistry"
    assert recognized("which robot is", "which robot is the best LeBot") and not recognized("which robot is", "Which robot is the")
    two = [{"a": "action", "p": .85, "quick": True}, {"a": "Action (S)", "p": .96, "quick": False}]
    early = "Physics, short answer. The integral of the Lagrangian with respect to"
    assert both_sure(two, early) and not both_sure([two[0], {**two[1], "p": .9}], early) and both_sure([two[0], {**two[1], "p": .75}], early + " time is what")
    assert not both_sure([two[0], {**two[1], "a": "work"}], early) and not both_sure(two, "Physics, multiple choice. " + early[23:])
    p = Player(lambda X: [0], 1.5); mc = "Chemistry, multiple choice. Which of the following is true about carbocations in SN1 and"
    p.hear(5, mc); p.voice = 11; p.tick(11.5); p.tick(12.1); assert not p.buzz; p.tick(12.3); assert p.buzz["why"] == "pause"
    p.plan = [{"t": 11, "lat": .5, "a": "W", "p": .3, "quick": True}, {"t": 12, "lat": .2, "a": "They are sp2 hybridized and planar", "p": .4, "quick": False}]
    assert p.answer(14)["a"] == "W"
    horses = "Math, short answer. Ethan has twenty horses and wants to find out which two of his horses are the fastest. He has a racetrack with five lanes, but he cannot time how long each horse"
    assert not really(horses) and really(horses + " takes. What is the") and really("Find the") and really("By name or number, order the following")
    six, five = {"t": 14.8, "a": "6", "p": .92, "quick": False}, {"t": 15.2, "a": "5", "p": .7, "quick": True}
    assert newest([six, five]) is six and newest([six, {**five, "p": .9}])["a"] == "5" and newest([five]) is five and newest([{**six, "t": 11}, five]) is five
    tri = "Chemistry, short answer. By name or number, rank the following three pairs of neighboring atoms by increasing bond angle: "
    assert first_item(tri + "one, axial axial") and not first_item(tri + "one") and not first_item(tri + "one, axial axial two, axial") and not first_item("What is one half of six")
    for a, buzzes in (("axial-equatorial (90), then equatorial-equatorial, then axial-axial", True), ("2, 3, 1", False)):
        p = Player(lambda X: [0], 1.5); p.hear(5, tri + "one, axial axial"); p.result(6, {"t": 5, "lat": 1, "heard": p.text, "a": a, "p": .95, "quick": False, "form": True}); assert bool(p.buzz) == buzzes
    p = Player(lambda X: [0], 1.5); p.hear(5, "It's like allowed one and a half seconds is what I told it because the rules say too. You know?")
    p.plan = [{"t": 4, "lat": .5, "a": "W", "p": .25, "quick": True}, {"t": 4, "lat": 1, "a": "no question yet", "p": .01, "quick": False}]
    p.tick(9); assert not p.buzz; p.plan.append({"t": 8, "lat": 1, "a": "7", "p": .2, "quick": False}); p.tick(9); assert p.buzz
    assert not really("Physics, short answer. A Wien filter is used in electron microscopes in order to only allow charged particles")
    assert not really("Solid oxide electrolysis cells show promise for the production of H2, which") and really("In plants, which hormone") and really("In plants, which of the") and not really("mRNA, which leaves the nucleus")
    long = "Chemistry, short answer. This substance is the third most concentrated ingredient behind sodium and chloride in"
    lac = [{"a": a, "p": p, "quick": q} for a, p, q in (("Lactate", .96, False), ("lactate", .3, True), ("Lactate", .95, False), ("Lactate (sodium lactate)", .9, False))]
    assert steady(lac, long) and not steady(lac, "Chemistry, short answer. This") and not steady(lac, long.replace("short answer", "multiple choice"))
    assert not steady([*lac[:3], {"a": "Sulfate", "p": .5, "quick": False}], long) and not steady(lac[:2], long)
    assert opening("so that toss was funny, good choice, what do you think?") is None and opening("Also seventeen, Math chart answered. What is") == 0 and opening("Toss-up chemistry model choice: the") == 0
    assert opening("that toss-up was so hard I thought, no way anyone gets it. Okay. Physics, short answer. What") == 65
    assert B.is_mc(tidy("physics model choice, a rowboat")) and tidy("Toss-up math should answer. What") == "Toss-up math short answer. What" and tidy("Also seventeen master dancers, while the") == "Also seventeen math short answer, while the" and opening("You're very confident. Also seventeen math short answer, while") == 23 and pause("energy short answer. The gold lab at UC Berkeley") == 3 and pause("energy short answer. What is the gold lab") == 1.5 and tidy("What should answer the model") == "What should answer the model"
    q = "Physics, short answer. What is the unit of electrical resistance used in"
    for bar, buzz in ((None, False), (.75, True)):
        assert Player(None).sure == SURE and Player(None, bar=.5).sure[True] == .6
        p = Player(lambda X: [.8], bar=bar); p.hear(1, q); p.result(2, {"t": 1, "lat": 1, "heard": q, "a": "ohm", "p": .8, "quick": False}); assert bool(p.buzz) == buzz
    p = Player(lambda X: [.5], bar=.4); p.run = 1.5; q = "Chemistry, short answer. What is the noble gas electron configuration"
    p.hear(1, q); p.result(1.2, {"t": 1, "lat": .2, "heard": q, "a": "argon", "p": .55, "quick": True}); assert p.buzz and not p.buzz["sure"]
    p.hear(2.1, q + " of vanadium"); assert p.want(2.1); p.window = 2.1; p.result(2.6, {"t": 2.1, "lat": .5, "heard": q + " of vanadium", "a": "[Ar] 4s2 3d3", "p": .9, "quick": True}); assert p.answer(3.25)["a"] == "[Ar] 4s2 3d3"
    q = "Energy, multiple choice. Which of the following properties of a covalent bond makes this type of drug effective?"
    say = lambda a, p, h, quick=False: {"t": 1, "lat": .5, "heard": h, "a": a, "p": p, "quick": quick}
    p = Player(lambda X: [.5], bar=.4); p.hear(1, q); p.result(1.5, say("X", .6, q, True)); p.result(1.5, say("It is strong and essentially irreversible", .8, q)); assert not p.buzz
    p.hear(2, q + " W, low electrical conductivity. X,"); assert p.buzz and p.answer(9)["a"] == "X"
    q = "math short answer: what is the exact value of the sine of fifteen degrees times the"
    p = Player(lambda X: [0]); p.run, p.window = 1.5, 2.3; p.hear(1, q); p.result(1.5, say("0.2588", .92, q, True)); assert p.buzz["sure"] and p.answer(1.6)["a"] == "0.2588"
    q += " cosine of fifteen"; p.hear(2.1, q); assert p.want(2.1); p.result(2.6, {**say("1/4", .95, q, True), "t": 2.1}); assert p.answer(3.75)["a"] == "1/4"
    q = "earth and space multiple choice. Which of the following statements about tropical cyclones is true? W, they typically"
    assert pause(q) == 8 and pause(q + " form there. X, they do. Y, they") == 3 and pause(q[:-19]) == 3
    q = "Biology, multiple choice. Genes separated by speciation are described by which of the following terms?"
    for a, p, w, yes in (("Orthologous", .8, "paralogous", 1), ("Residual volume", .87, "tidal volume", 1), ("3", .93, "2", 1), ("Red (and far-red)", .93, "blue", 1), ("They are orthologous genes", .97, "paralogous", 0),
                         ("sand", .8, "clay", 0), ("3/64", .97, "2", 0), ("B-type", .97, "O", 0), ("Phyllosilicates", .97, "Sorosilicate", 0), ("W", .97, "clay", 0)):
        c = {"t": 1, "lat": 1, "heard": q, "a": a, "p": p, "quick": False}
        assert fits(c, f"{q} W, {w}. X") == bool(yes) and not fits(c, q) and not fits(c, f"{q} W, {w}. X, this. Y, that"), a
    p = Player(lambda X: [0], 1.5); p.hear(1, q); p.result(2, {"t": 1, "lat": 1, "heard": q, "a": "Orthologous", "p": .8, "quick": False}); assert not p.buzz
    p.hear(3, q + " W, paralogous. X"); assert p.buzz["why"] == "worded like W" and p.answer(4.4)["a"] == "Orthologous"
    assert [as_choice(a, "Space, multiple choice. " + x) for a, x in (("Elliptical galaxy", "This is what type of galaxy?"), ("First law of thermodynamics", "This is which law of thermodynamics?"), ("Tidal volume", "Which of these is it?"))] == ["Elliptical", "First", "Tidal volume"]
    signs = "Chemistry, multiple choice. Which of the following gives the signs of delta H and delta S?W: negative negative."
    assert patterned(signs) and patterned(signs + " X:") and patterned(signs + " X: negative positive. Y:") and patterned(signs.replace("W:", " w")) and not patterned(signs[:-10]) and not patterned(signs + " X: negative positive. Y: positive")
    p = Player(lambda X: [0], 1.5); p.hear(5, signs); c = {"t": 5, "lat": 1, "heard": signs, "a": "positive, positive", "p": .97, "quick": False}
    p.result(6, dict(c)); assert not p.buzz; p.result(6.1, {**c, "form": True}); assert p.buzz["why"] == "sure"
    assert verdict("That is correct next one".split()) and verdict("sorry in correct".split()) is False and verdict("That's incorrect".split()) is False and verdict("Dim Correct.".split()) is False and verdict("DIMM correct".split()) is False and verdict("Correct!".split()) and verdict("Yes, correct.".split()) and verdict("Tim correct".split()) is None and verdict("What is the".split()) is None
    assert not REALLY.search("Lucas is studying transcription, the process where DNA is converted into mRNA, which can later be used") and REALLY.search("In which organelle") and REALLY.search("Water does what") and REALLY.search("At night, how")
    assert not finished({"why": "pause", "heard": signs}) and finished({"why": "sure", "heard": signs + " X: a b. Y: c d. Z: e f."})
    assert finished({"why": "sure", "heard": "What gas is this?"}) and not finished({"why": "sure", "heard": "What gas is"}) and not finished({"why": "choice Z", "heard": "Multiple choice. Which gas? W, neon. X, argon. Y, xenon. Z,"})
    ws = [float(x) for x in sys.argv[1:]] or BARS
    sys.argv = ["x", "1.5", ".5"]
    import vod_early as E
    E.QSURE = SURE[True]
    for w in ws:
        E.WIN, m, n, bad = w, load(w), 0, []
        for v in E.NSBA:
            for k, (plan, heard) in E.match(v).items():
                a, b = E.play(plan, heard, m, BARS[w], gold="W"), replay(plan, heard, m, w)
                n += 1
                if (a[0] is None) != (b[0] is None) or a[0] is not None and (abs(a[0] - b[0]) > .03 or a[2] != b[1]):
                    bad.append((v, k, a, b))
        print(f"window {w}: {n - len(bad)} of {n} recorded questions buzz at the same moment for the same reason as the simulation", *bad[:6], sep="\n   ")
