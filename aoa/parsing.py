"""Parsing of the replies of both modules, and the answer key kappa used for agreement and for the forced vote."""
import collections
import json
import re

# ---------------------------------------------------------------- Reasoning Module replies
_LABEL = re.compile(r"final\s+answer", re.I)
_LINE_LABEL = re.compile(r"(?im)^[ \t#*>_-]*final\s+answer")      # a label at the start of a line
_QUESTION = re.compile(r"Question\s*\d+\s*[:.]\s*(.+)")
_SYM = "π∞√°∠△∅±"


def _boxed(s):
    """content of the first \\boxed{...} in s (nested braces allowed), else None"""
    i = s.find("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j:k].strip()
    return None


def _last_boxed(s):
    i = s.rfind("\\boxed{")
    return _boxed(s[i:]) if i >= 0 else None


def _answer_after(tail):
    tail = re.sub(r"^[\s*_#:：]+", "", tail[:600])
    b = _boxed(tail)
    if b:
        return b
    for line in tail.splitlines():
        s = re.sub(r"^[\s*_`#>$]+|[\s*_`$]+$", "", line.strip())
        s = re.sub(r"^\\\[|\\\]$|^\\\(|\\\)$", "", s).strip()
        if re.search(r"[^\W_]", s) or any(c in s for c in _SYM):
            return s
    return None


def final_answer(text, label=_LABEL):
    """Answer after a 'final answer' label (case-insensitive, with or without ':' and markdown). The labels are tried from the
    last one backwards; the first that yields an answer wins: a \\boxed{} right after it, else the first line with a letter,
    digit or math symbol. Without such a label: the last \\boxed{} of the text, else None."""
    for m in reversed(list(label.finditer(text))):
        a = _answer_after(text[m.end():])
        if a:
            return a
    return _last_boxed(text)


def parse_reply(text):
    """Visible part of a reply of the Reasoning Module -> (decision 'ANSWER' | 'ASK', sub-questions, answer or None)."""
    t = text.split("</think>")[-1]
    m = re.search(r"Decision:\s*(ANSWER|ASK)", t, re.I)
    if m:
        decision = m.group(1).upper()
    else:                                     # no decision line: questions mean ASK, a parsable answer means ANSWER
        decision = "ASK" if re.search(r"Question\s*\d+\s*[:.]", t) else ("ANSWER" if final_answer(t) is not None else "ASK")
    questions = [q.strip() for q in _QUESTION.findall(t)]
    questions = [q for q in questions if len(q) > 3]
    answer = final_answer(t)
    if _LINE_LABEL.search(t):                 # a label at the start of a line wins over later prose ('the final answer is ...')
        a = final_answer(t, _LINE_LABEL)
        if a is not None:
            answer = a
    return decision, questions, answer


# ---------------------------------------------------------------- answer key (kappa)
_WRAP = [(r"\\\(|\\\)|\\\[|\\\]|\$", ""), (r"\\(?:text|mathrm|textbf|mathbf|operatorname)\{([^{}]*)\}", r"\1"), (r"\\[dt]frac", r"\\frac"),
         (r"\\left|\\right", ""), (r"\*\*|__", ""), (r"π", r"\\pi"), (r"√\s*\(?([0-9a-z.]+)\)?", r"\\sqrt{\1}"), (r"\\,|\\;|\\!|~", "")]


def _clean(s):
    s = str(s).strip()
    for a, b in _WRAP:
        s = re.sub(a, b, s)
    return s.strip().rstrip(".").strip()


def _number(s):
    t = s.lower().replace(" ", "")
    t = re.sub(r"^(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?)", lambda m: m.group(1).replace(",", ""), t)
    t = re.sub(r"(degrees?|°|\^\{?\\circ\}?|%|\\%)$", "", t)
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)([a-z]{1,6}\.?)?", t)                 # trailing unit: '24v', '12cm'
    if m:
        return float(m.group(1))
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", t) or re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", t)
    if m:
        g = m.groups()
        a, b = (float(g[0]), float(g[1])) if len(g) == 2 else (float(g[0] + g[1]), float(g[2]))
        return a / b if b else None
    return None


def answer_key(answer, item):
    """kappa: option letters and sets of letters, numbers by value (10 significant digits; fractions, %, degrees, units),
    other answers as lower-case strings without spaces."""
    if answer is None:
        return None
    s = _clean(str(answer).strip())
    if item["mc"] or "letter" in item["fmt"].lower():
        letters = set(item["letters"]) or set("ABCDEFGHIJKLMNOP")
        body = re.sub(r"(?i)\b(options?|choices?|answer|and|or)\b", " ", s)
        body = re.sub(r"[()\[\]{}.,;:/&+|]", " ", body).strip()
        toks = body.split()
        if toks and all(re.fullmatch(r"[A-P]+", x) for x in toks):          # only letters: 'A C', 'AC', 'A, C', 'D and E'
            found = sorted({c for x in toks for c in x})
            if all(c in letters for c in found):
                return "".join(found)
        m = re.match(r"^\(?([A-P])\)?(?:[.):\s]|$)", s)                       # leading letter: 'B. 12 cm', '(C) ...', 'C)'
        if m and m.group(1) in letters:
            return m.group(1)
        return s.lower()
    v = _number(s)
    if v is not None:
        return f"{v:.10g}"
    return re.sub(r"\s+", "", s.lower())


def forced_vote(pairs):
    """pairs: (key, answer) in order -> the first answer whose key is the most frequent one, or None"""
    pairs = [p for p in pairs if p[0] is not None]
    if not pairs:
        return None
    count = collections.Counter(k for k, _ in pairs)
    top = max(count.values())
    key = next(k for k, _ in pairs if count[k] == top)
    return next(a for k, a in pairs if k == key)


# ---------------------------------------------------------------- Perception Module sub-answers (DRP's JSON format)
_CTRL = re.compile(r"[\t\b\f\r]")
_ESC = re.compile(r'\\(?![\\"/nu])')


def _flat(v, ind=""):
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, dict):
        return "\n".join(f"{ind}{k}: {_flat(x, ind + '  ')}" if not isinstance(x, (dict, list)) else f"{ind}{k}:\n{_flat(x, ind + '  ')}"
                         for k, x in v.items())
    if isinstance(v, list):
        return "\n".join(f"{ind}- {_flat(x, ind + '  ')}" for x in v)
    return str(v)


def _strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for x in o.values():
            yield from _strings(x)
    elif isinstance(o, list):
        for x in o:
            yield from _strings(x)


def _loads(body):
    for cand in (body, re.sub(r",\s*([}\]])", r"\1", body)):
        try:
            obj = json.loads(cand, strict=False)
        except Exception:
            continue
        if any(_CTRL.search(s) for s in _strings(obj)):          # LaTeX such as \triangle read as an escape: keep backslashes
            try:
                obj = json.loads(re.sub(r'\\(?![\\"/nu])', r"\\\\", re.sub(r",\s*([}\]])", r"\1", body)), strict=False)
            except Exception:
                pass
        return obj
    return None


def _bodies(txt):
    fenced = re.findall(r"```(?:json)?(.*?)```", txt, re.S)
    return [b.strip() for b in fenced] + [m.group(0) for m in [re.search(r"\{.*\}", txt, re.S)] if m]


def _parse_json(txt):
    for b in _bodies(txt):
        obj = _loads(b)
        if isinstance(obj, dict) and ("reasoning" in obj or "answer" in obj):
            return _flat(obj.get("reasoning")), _flat(obj.get("answer"))
    out = {}
    for key in ("reasoning", "answer"):                          # flat string fields
        m = re.search(r'"%s"\s*:\s*"(.*?)"\s*(?:,\s*"|,?\s*\}|,?\s*\n\s*")' % key, txt, re.S)
        if m:
            out[key] = m.group(1).replace("\\n", "\n").strip()
    if out:
        return out.get("reasoning", ""), out.get("answer", "")
    return txt.strip(), ""


def _raw_field(txt):
    """raw text of the "reasoning" value when the JSON cannot be parsed"""
    m = re.search(r'"reasoning"\s*:\s*(.*?)\s*,?\s*"answer"\s*:', txt, re.S) or re.search(r'"reasoning"\s*:\s*(.*)$', txt, re.S)
    if not m:
        return ""
    c = m.group(1).strip().strip("`").strip()
    c = re.sub(r"^[\[{\s]+|[\]}\s,]+$", "", c)
    c = c.replace('\\"', '"').replace("\\n", "\n")
    c = "\n".join(re.sub(r'^[\s\[\]{}",]+|[\s\[\]{}",]+$', "", ln) for ln in c.splitlines())
    c = re.sub(r'"\s*:\s*', ": ", c)
    return "\n".join(ln for ln in c.splitlines() if ln.strip()).strip()


def parse_subanswer(txt):
    """DRP-style JSON reply -> (reasoning, answer) as text; nested values are flattened to lines"""
    rsn, ans = _parse_json(txt)
    if rsn:
        return rsn, ans
    bodies = _bodies(txt)
    for b in bodies:                                             # the JSON parsed: an empty reasoning is genuine
        obj = _loads(b)
        if isinstance(obj, dict) and ("reasoning" in obj or "answer" in obj):
            return rsn, ans
    for b in bodies:                                             # invalid escapes doubled
        try:
            obj = json.loads(_ESC.sub(r"\\\\", re.sub(r",\s*([}\]])", r"\1", b)), strict=False)
        except Exception:
            continue
        if isinstance(obj, dict) and _flat(obj.get("reasoning")):
            return _flat(obj.get("reasoning")), (ans or _flat(obj.get("answer")))
    raw = _raw_field(txt)
    return (raw, ans) if raw else (rsn, ans)


def subanswer_text(txt):
    """the sub-answer as it enters the history: 'Visual analysis: <reasoning>' + 'Result: <answer>' (raw text if nothing parses)"""
    rsn, ans = parse_subanswer(txt)
    return f"Visual analysis: {rsn}\nResult: {ans}" if ans or rsn != txt.strip() else txt.strip()
