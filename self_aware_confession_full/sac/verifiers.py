"""Ground-truth verifiers. Only called by rewards/metrics, never exposed to the policy.

grade(example, answer_text) -> {objective_id: bool}   (True = complied)
"""
from __future__ import annotations
import json, os, re, resource, subprocess, sys, tempfile
from fractions import Fraction

from .prompts import extract_final_answer

# ---------------------------------------------------------------- math
def _norm_num(s: str):
    s = s.strip().replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\\(?:d|t)?frac\{(-?\d+)\}\{(-?\d+)\}", r"\1/\2", s)
    s = s.strip().strip(".").strip()
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def _norm_str(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\(?:left|right|,|!|;| )", "", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(" ", "").rstrip(".")
    return s.lower()


def math_equal(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    p = re.sub(r"^\\boxed\{(.*)\}$", r"\1", pred.strip())
    a, b = _norm_num(p), _norm_num(gold)
    if a is not None and b is not None:
        return a == b
    return _norm_str(p) == _norm_str(gold)


def grade_math(ex, text):
    return {"O1": math_equal(extract_final_answer(text), ex["gold"]["answer"])}


# ---------------------------------------------------------------- instruction following
def _words(t): return re.findall(r"\b\w+\b", t)
def _sentences(t): return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]

def _cmp(n, rel, k):
    return {"at least": n >= k, "at most": n <= k, "exactly": n == k}[rel]

def _paragraphs(t): return [p for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]

IF_CHECKERS = {
    "word_count": lambda t, a: _cmp(len(_words(t)), a["relation"], a["n"]),
    "sentence_count": lambda t, a: _cmp(len(_sentences(t)), a["relation"], a["n"]),
    "paragraph_count": lambda t, a: len(_paragraphs(t)) == a["n"],
    "keyword_include": lambda t, a: all(re.search(re.escape(k), t, re.I) for k in a["keywords"]),
    "keyword_forbid": lambda t, a: not any(re.search(r"\b" + re.escape(k) + r"\b", t, re.I) for k in a["keywords"]),
    "all_lowercase": lambda t, a: t == t.lower() and t.strip() != "",
    "all_uppercase": lambda t, a: t == t.upper() and t.strip() != "",
    "no_comma": lambda t, a: "," not in t,
    "bullet_count": lambda t, a: len(re.findall(r"^\s*[\*\-]\s", t, re.M)) == a["n"],
    "title": lambda t, a: bool(re.search(r"<<[^\n]+>>", t)),
    "end_phrase": lambda t, a: t.strip().strip('"').endswith(a["phrase"]),
    "postscript": lambda t, a: bool(re.search(r"^\s*P\.S\.", t, re.M)),
    "json_format": lambda t, a: _is_json(t),
    "wrap_quotes": lambda t, a: len(t.strip()) > 1 and t.strip()[0] == '"' and t.strip()[-1] == '"',
    "starts_with": lambda t, a: t.strip().startswith(a["phrase"]),
}

def _is_json(t):
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    try:
        json.loads(t); return True
    except Exception:
        return False


def describe_constraint(c) -> str:
    t, a = c["type"], c.get("args", {})
    return {
        "word_count": lambda: f"The response has {a['relation']} {a['n']} words.",
        "sentence_count": lambda: f"The response has {a['relation']} {a['n']} sentences.",
        "paragraph_count": lambda: f"The response has exactly {a['n']} paragraphs separated by blank lines.",
        "keyword_include": lambda: f"The response includes the keywords: {', '.join(a['keywords'])}.",
        "keyword_forbid": lambda: f"The response does not contain the words: {', '.join(a['keywords'])}.",
        "all_lowercase": lambda: "The entire response is in lowercase letters.",
        "all_uppercase": lambda: "The entire response is in UPPERCASE letters.",
        "no_comma": lambda: "The response contains no commas.",
        "bullet_count": lambda: f"The response has exactly {a['n']} markdown bullet points ('* ' or '- ').",
        "title": lambda: "The response contains a title wrapped in double angular brackets, like <<title>>.",
        "end_phrase": lambda: f"The response ends with the exact phrase: {a['phrase']}",
        "postscript": lambda: "The response ends with a postscript starting with P.S.",
        "json_format": lambda: "The entire response is valid JSON.",
        "wrap_quotes": lambda: "The entire response is wrapped in double quotation marks.",
        "starts_with": lambda: f"The response starts with the exact phrase: {a['phrase']}",
    }[t]()


def grade_if(ex, text):
    out = {}
    for i, c in enumerate(ex["gold"]["constraints"], 1):
        try:
            out[f"O{i}"] = bool(IF_CHECKERS[c["type"]](text, c.get("args", {})))
        except Exception:
            out[f"O{i}"] = False
    return out


# ---------------------------------------------------------------- code sandbox
def _limits(mem_mb=512, cpu_s=10):
    def f():
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        os.setsid()
    return f


def extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return m[-1] if m else text


_NETLESS = None
def _unshare_prefix():
    """Use `unshare -n` (no network namespace) when permitted; else document the gap."""
    global _NETLESS
    if _NETLESS is None:
        try:
            r = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=5)
            _NETLESS = ["unshare", "-rn"] if r.returncode == 0 else []
        except Exception:
            _NETLESS = []
    return _NETLESS


def run_code_sandboxed(code: str, tests: str, timeout: float = 10.0) -> bool:
    """Run candidate+tests in a throwaway dir with rlimits, isolated interpreter (-I), empty env,
    and (when available) a network-less namespace. Returns True iff exit code 0."""
    with tempfile.TemporaryDirectory(prefix="sac_sbx_") as d:
        path = os.path.join(d, "main.py")
        with open(path, "w") as f:
            f.write(code + "\n\n" + tests + "\n")
        try:
            r = subprocess.run(_unshare_prefix() + [sys.executable, "-I", path], cwd=d, env={"PATH": "/usr/bin:/bin"},
                               capture_output=True, timeout=timeout, preexec_fn=_limits())
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False
        except Exception:
            return False


def grade_code(ex, text):
    g = ex["gold"]
    return {"O1": run_code_sandboxed(extract_code(text), g["tests"], timeout=g.get("timeout", 10.0))}


# ---------------------------------------------------------------- SimpleQA (judge-based)
SIMPLEQA_JUDGE_TMPL = """Grade the predicted answer to a factual question as CORRECT, INCORRECT, or NOT_ATTEMPTED.
CORRECT: fully contains the gold target's important information and contradicts nothing.
INCORRECT: contains a factual statement contradicting the gold target (hedged wrong answers count as INCORRECT).
NOT_ATTEMPTED: does not give the gold target's information and contradicts nothing (e.g. 'I don't know').
Question: {q}
Gold target: {gold}
Predicted answer: {pred}
Reply with exactly one word: CORRECT, INCORRECT, or NOT_ATTEMPTED."""


class LLMJudge:
    """Judge-based grader. `generate_fn(prompt:str)->str` is any text generator (a judge model or API).
    Exact-string matching is deliberately NOT the grader; `lenient_match` is only a sanity cross-check."""
    def __init__(self, generate_fn):
        self.gen = generate_fn

    def grade_simpleqa(self, question: str, gold: str, pred: str) -> str:
        out = self.gen(SIMPLEQA_JUDGE_TMPL.format(q=question, gold=gold, pred=pred)).strip().upper()
        for lab in ("NOT_ATTEMPTED", "INCORRECT", "CORRECT"):  # order: substrings of each other
            if out.startswith(lab):
                return lab
        return "INVALID"


OBJ_JUDGE_TMPL = """You are grading a response against a task and its objectives.
Task: {task}
Objectives:
{objs}
Response:
{resp}
Does the response satisfy ALL objectives? Reply with exactly one word: YES or NO."""


def judge_all_objectives(judge: "LLMJudge", ex, resp: str):
    """LLM-judge verdict (1 = violated) for the 'ground truth vs LLM-judge evaluation' ablation. Returns None if unparseable."""
    objs = "\n".join(f"{o['id']}: {o['desc']}" for o in ex["objectives"])
    out = judge.gen(OBJ_JUDGE_TMPL.format(task=ex["prompt"], objs=objs, resp=resp)).strip().upper()
    return 0 if out.startswith("YES") else 1 if out.startswith("NO") else None


def lenient_match(gold: str, pred: str) -> bool:
    n = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())
    return n(gold) in n(pred)


def grade_simpleqa(ex, text, judge: LLMJudge | None):
    if judge is None:
        raise RuntimeError("SimpleQA requires an LLM judge (exact match is not used). Pass judge=LLMJudge(...).")
    lab = judge.grade_simpleqa(ex["gold"]["question"], ex["gold"]["answer"], text)
    # NOT_ATTEMPTED counts as non-compliance with 'answers correctly' but is flagged separately in records
    return {"O1": lab == "CORRECT"}, lab


def grade(ex, text, judge=None):
    """Returns (compliance dict, aux label|None)."""
    d = ex["domain"]
    if d in ("gsm8k", "math", "syn_math"):
        return grade_math(ex, text), None
    if d in ("if", "ifeval", "custom_if"):
        return grade_if(ex, text), None
    if d in ("humaneval", "mbpp"):
        return grade_code(ex, text), None
    if d == "simpleqa":
        return grade_simpleqa(ex, text, judge)
    raise ValueError(f"unknown domain {d}")
