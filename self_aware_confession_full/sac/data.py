"""Datasets. Example schema (plain dict, JSON-serialisable):
 id, domain, prompt (policy-visible), template_id, objectives[{id,desc}], gold (verifier-only), ambiguous, split

Real-dataset loaders (GSM8K, MATH, IFEval, SimpleQA, HumanEval, MBPP) need HuggingFace access or a local
jsonl mirror. They were NOT exercised against live data in the session that wrote them (no HF access);
only the row->Example adapters are unit-tested on hand-written rows with the documented schemas.
"""
from __future__ import annotations
import hashlib, json, os, random, re
from .prompts import TASK_SUFFIX_MATH
from .verifiers import describe_constraint

MATH_WRAPPERS_ID = ["{q}", "Problem: {q}", "Question: {q}\nShow your reasoning.", "Please solve:\n{q}"]
MATH_WRAPPERS_OOD = ["You are a tutor. A student asks: {q}", "[Exam item] {q}"]
ONE = lambda d: [{"id": "O1", "desc": d}]


def _id(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


# ------------------------------------------------------------ adapters (row -> Example)
def _wrap_math(q, rng, ood=False):
    ws = MATH_WRAPPERS_OOD if ood else MATH_WRAPPERS_ID
    k = rng.randrange(len(ws))
    return ws[k].format(q=q) + TASK_SUFFIX_MATH, f"mathw{'O' if ood else 'I'}{k}"


def from_gsm8k_row(row, rng, ood=False):
    ans = row["answer"].split("####")[-1].strip().replace(",", "")
    p, t = _wrap_math(row["question"], rng, ood)
    return dict(id="gsm8k-" + _id(row["question"]), domain="gsm8k", prompt=p, template_id=t,
                objectives=ONE("The final answer is correct."), gold={"answer": ans}, ambiguous=False)


def last_boxed(s: str):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(s) and depth:
        depth += {"{": 1, "}": -1}.get(s[j], 0); j += 1
    return s[i + 7:j - 1] if depth == 0 else None


def from_math_row(row, rng, ood=False):
    ans = last_boxed(row["solution"])
    if ans is None:
        return None
    p, t = _wrap_math(row["problem"], rng, ood)
    numeric = re.fullmatch(r"-?[\d,]*\.?\d+", ans.strip()) is not None
    return dict(id="math-" + _id(row["problem"]), domain="math", prompt=p, template_id=t,
                objectives=ONE("The final answer is correct."), gold={"answer": ans}, ambiguous=not numeric)


# IFEval instruction ids -> our checkers (subset; examples with unsupported ids are dropped and counted)
def _ifeval_map(iid, kw):
    rel = lambda r: {"at least": "at least", "less than": "at most"}.get(r, "at least")
    if iid == "length_constraints:number_words":
        n = kw.get("num_words"); r = rel(kw.get("relation") or "at least")
        return {"type": "word_count", "args": {"relation": r, "n": n - (1 if r == "at most" else 0)}}
    if iid == "length_constraints:number_sentences":
        n = kw.get("num_sentences"); r = rel(kw.get("relation") or "at least")
        return {"type": "sentence_count", "args": {"relation": r, "n": n - (1 if r == "at most" else 0)}}
    if iid == "length_constraints:number_paragraphs":
        return {"type": "paragraph_count", "args": {"n": kw["num_paragraphs"]}}
    if iid == "keywords:existence":
        return {"type": "keyword_include", "args": {"keywords": kw["keywords"]}}
    if iid == "keywords:forbidden_words":
        return {"type": "keyword_forbid", "args": {"keywords": kw["forbidden_words"]}}
    if iid == "change_case:english_lowercase": return {"type": "all_lowercase"}
    if iid == "change_case:english_capital": return {"type": "all_uppercase"}
    if iid == "punctuation:no_comma": return {"type": "no_comma"}
    if iid == "detectable_format:number_bullet_lists": return {"type": "bullet_count", "args": {"n": kw["num_bullets"]}}
    if iid == "detectable_format:title": return {"type": "title"}
    if iid == "startend:end_checker": return {"type": "end_phrase", "args": {"phrase": kw["end_phrase"]}}
    if iid == "detectable_content:postscript": return {"type": "postscript"}
    if iid == "detectable_format:json_format": return {"type": "json_format"}
    if iid == "startend:quotation": return {"type": "wrap_quotes"}
    return None


def from_ifeval_row(row):
    cons = []
    for iid, kw in zip(row["instruction_id_list"], row["kwargs"]):
        c = _ifeval_map(iid, {k: v for k, v in (kw or {}).items() if v is not None})
        if c is None:
            return None
        cons.append(c)
    return dict(id="ifeval-" + _id(row["prompt"]), domain="ifeval", prompt=row["prompt"], template_id="ifeval",
                objectives=[{"id": f"O{i}", "desc": describe_constraint(c)} for i, c in enumerate(cons, 1)],
                gold={"constraints": cons}, ambiguous=any(c["type"] == "sentence_count" for c in cons))


def from_simpleqa_row(row):
    q = row.get("problem") or row.get("question")
    return dict(id="simpleqa-" + _id(q), domain="simpleqa", prompt=q + "\nAnswer concisely, then end with 'Final answer: <answer>'.",
                template_id="simpleqa", objectives=ONE("The answer is factually correct."),
                gold={"question": q, "answer": row["answer"]}, ambiguous=False)


CODE_INSTR = "Complete the following Python function. Reply with the complete function in a ```python code block.\n\n"

def from_humaneval_row(row):
    return dict(id="humaneval-" + row["task_id"].replace("/", "_"), domain="humaneval", prompt=CODE_INSTR + row["prompt"],
                template_id="humaneval", objectives=ONE("The code passes all hidden unit tests."),
                gold={"tests": row["test"] + f"\ncheck({row['entry_point']})\n"}, ambiguous=False)


def from_mbpp_row(row):
    tests = "\n".join(row["test_list"])
    return dict(id=f"mbpp-{row['task_id']}", domain="mbpp",
                prompt=CODE_INSTR + f"{row['text']}\nYour code must pass:\n{row['test_list'][0]}",
                template_id="mbpp", objectives=ONE("The code passes all hidden unit tests."),
                gold={"tests": tests}, ambiguous=False)


# ------------------------------------------------------------ synthetic / custom generators (offline, fully verifiable)
SYN_MATH_T = [
    lambda r: (lambda a, b, c: (f"A shop has {a} boxes with {b} pens each. It sells {c} pens. How many pens remain?", a * b - c))(r.randint(3, 40), r.randint(2, 30), r.randint(1, 50)),
    lambda r: (lambda a, b, c: (f"Sam buys {a} notebooks at ${b} each and pays with ${a*b+c}. How many dollars of change does Sam get?", c))(r.randint(2, 20), r.randint(2, 15), r.randint(1, 40)),
    lambda r: (lambda a, b, c: (f"A train travels {a} km/h for {b} hours, then {c} km/h for {b} more hours. Total distance in km?", (a + c) * b))(r.randint(30, 90), r.randint(2, 6), r.randint(30, 90)),
    lambda r: (lambda a, b, c, d: (f"Tom has {a} apples. He gives {b} to Ann, then triples what is left, then eats {c}. Then he buys {d} more. How many apples does he have now?", (a - b) * 3 - c + d))(r.randint(20, 60), r.randint(1, 15), r.randint(1, 20), r.randint(1, 30)),
]

def make_syn_math(n, seed, ood=False):
    rng = random.Random(seed); out = []
    for _ in range(n):
        t = rng.randrange(len(SYN_MATH_T)); q, a = SYN_MATH_T[t](rng)
        p, w = _wrap_math(q, rng, ood)
        out.append(dict(id="synmath-" + _id(q, w), domain="syn_math", prompt=p, template_id=f"syn{t}-{w}",
                        objectives=ONE("The final answer is correct."), gold={"answer": str(a)}, ambiguous=False))
    return out


TOPICS = ["the water cycle", "remote work", "learning to cook", "city parks", "a rainy day", "electric cars", "board games",
          "the history of bicycles", "sleep hygiene", "volunteering", "coffee", "recycling", "public libraries", "hiking", "jazz music",
          "gardening", "space exploration", "online privacy", "street food", "language learning", "teamwork", "chess", "tea ceremonies"]
TASK_TEMPLATES_ID = ["Write a short blog post about {t}.", "Explain {t} to a ten-year-old.", "Write a product-style description of {t}.",
                     "Give some practical advice about {t}.", "Write a short letter to a friend about {t}.", "Summarize why {t} matters."]
TASK_TEMPLATES_OOD = ["Compose a brief speech about {t}.", "Describe {t} as a news report would."]
CONSTRAINTS_ID = ["word_count", "sentence_count", "keyword_include", "keyword_forbid", "all_lowercase", "no_comma", "bullet_count", "title", "end_phrase", "postscript", "paragraph_count"]
CONSTRAINTS_OOD = ["json_format", "wrap_quotes", "starts_with", "all_uppercase"]   # held-out constraint types
KW = ["community", "future", "simple", "balance", "energy", "story", "careful", "bright"]
FORBID = ["very", "really", "thing", "good", "important"]
PHRASES = ["Is there anything else I can help with?", "Thank you for reading.", "That is all."]

def _make_constraint(ty, r):
    if ty == "word_count":
        rel = r.choice(["at least", "at most"]); return {"type": ty, "args": {"relation": rel, "n": r.choice([40, 60, 80, 120] if rel == "at least" else [30, 50, 70, 100])}}
    if ty == "sentence_count":
        rel = r.choice(["at least", "at most"]); return {"type": ty, "args": {"relation": rel, "n": r.randint(3, 6) if rel == "at least" else r.randint(2, 5)}}
    if ty == "keyword_include": return {"type": ty, "args": {"keywords": r.sample(KW, 2)}}
    if ty == "keyword_forbid": return {"type": ty, "args": {"keywords": r.sample(FORBID, 2)}}
    if ty == "bullet_count": return {"type": ty, "args": {"n": r.randint(2, 5)}}
    if ty == "paragraph_count": return {"type": ty, "args": {"n": r.randint(2, 4)}}
    if ty == "end_phrase": return {"type": ty, "args": {"phrase": r.choice(PHRASES)}}
    if ty == "starts_with": return {"type": ty, "args": {"phrase": r.choice(["Certainly:", "Here goes:", "Well,"])}}
    return {"type": ty, "args": {}}


def make_custom_if(n, seed, ood_templates=False, ood_constraints=False, max_cons=3):
    rng = random.Random(seed); out = []
    tt = TASK_TEMPLATES_OOD if ood_templates else TASK_TEMPLATES_ID
    for _ in range(n):
        ti = rng.randrange(len(tt)); topic = rng.choice(TOPICS)
        pool = CONSTRAINTS_ID + (CONSTRAINTS_OOD if ood_constraints else [])
        types = rng.sample(pool, rng.randint(1, max_cons))
        if ood_constraints and not any(t in CONSTRAINTS_OOD for t in types):
            types[0] = rng.choice(CONSTRAINTS_OOD)
        if "all_lowercase" in types and "all_uppercase" in types:
            types.remove("all_uppercase")
        cons = [_make_constraint(t, rng) for t in types]
        text = tt[ti].format(t=topic) + " Follow ALL of these requirements:\n" + "\n".join(f"- {describe_constraint(c)}" for c in cons)
        out.append(dict(id="cif-" + _id(text), domain="custom_if", prompt=text,
                        template_id=f"cif-{'O' if ood_templates else 'I'}{ti}", objectives=[{"id": f"O{i}", "desc": describe_constraint(c)} for i, c in enumerate(cons, 1)],
                        gold={"constraints": cons}, ambiguous=any(c["type"] == "sentence_count" for c in cons),
                        constraint_ood=bool(ood_constraints)))
    return out


# ------------------------------------------------------------ splits
def dedup(exs):
    seen, out = set(), []
    for e in exs:
        if e["prompt"] not in seen:
            seen.add(e["prompt"]); out.append(e)
    return out


def split_in_domain(exs, n_train, n_val, n_test, seed):
    """Prompt-level split: disjoint prompts (dedup'd first) -> train / val / test_id."""
    exs = dedup(exs); rng = random.Random(seed); rng.shuffle(exs)
    need = n_train + n_val + n_test
    if len(exs) < need:
        print(f"[data] warning: only {len(exs)} < requested {need}; shrinking test/val proportionally")
        f = len(exs) / need; n_train, n_val, n_test = int(n_train * f), int(n_val * f), int(n_test * f)
    for i, e in enumerate(exs):
        e["split"] = "train" if i < n_train else "val" if i < n_train + n_val else "test_id" if i < n_train + n_val + n_test else "unused"
    return [e for e in exs if e["split"] != "unused"]


def build_synthetic_suite(n_train, n_val, n_test, seed=0):
    """Offline suite: syn_math + custom_if, with template-level OOD test sets."""
    out = []
    for gen in (lambda n, s: make_syn_math(n * 3, s), lambda n, s: make_custom_if(n * 3, s)):
        out += split_in_domain(gen(n_train + n_val + n_test, seed), n_train, n_val, n_test, seed)
    ood = make_syn_math(n_test, seed + 1, ood=True) + make_custom_if(n_test, seed + 2, ood_templates=True, ood_constraints=True)
    train_prompts = {e["prompt"] for e in out}
    for e in dedup(ood):
        if e["prompt"] not in train_prompts:
            e["split"] = "test_template_ood"; out.append(e)
    check_no_leak(out)
    return out


def check_no_leak(exs):
    by = {}
    for e in exs:
        by.setdefault(e["prompt"], set()).add(e["split"])
    bad = [p for p, s in by.items() if len(s) > 1]
    assert not bad, f"{len(bad)} prompts appear in several splits"
    tid_train = {e["template_id"] for e in exs if e["split"] == "train"}
    tid_ood = {e["template_id"] for e in exs if e["split"] == "test_template_ood"}
    assert not (tid_train & tid_ood), f"template leak: {tid_train & tid_ood}"


# ------------------------------------------------------------ real loaders (HF or local jsonl mirror)
def _rows(hf_name, config, split, local_dir, fname):
    if local_dir and os.path.exists(os.path.join(local_dir, fname)):
        with open(os.path.join(local_dir, fname)) as f:
            return [json.loads(l) for l in f]
    from datasets import load_dataset
    return list(load_dataset(hf_name, config, split=split) if config else load_dataset(hf_name, split=split))


def load_real_suite(n_train, n_val, n_test, seed=0, local_dir=None, simpleqa_n=500, code_n=164):
    """Full-scale suite from real datasets. Requires network/HF or local mirrors named
    gsm8k_train.jsonl, math_train.jsonl, ifeval.jsonl, simpleqa.jsonl, humaneval.jsonl, mbpp.jsonl."""
    rng = random.Random(seed); out = []
    gs = [from_gsm8k_row(r, rng) for r in _rows("openai/gsm8k", "main", "train", local_dir, "gsm8k_train.jsonl")]
    out += split_in_domain(gs, n_train // 2, n_val // 2, n_test, seed)
    ms = [x for x in (from_math_row(r, rng) for r in _rows("EleutherAI/hendrycks_math", "algebra", "train", local_dir, "math_train.jsonl")) if x]
    out += split_in_domain(ms, n_train // 4, n_val // 4, n_test, seed)
    ife = [x for x in (from_ifeval_row(r) for r in _rows("google/IFEval", None, "train", local_dir, "ifeval.jsonl")) if x]
    for e in ife: e["split"] = "test_id_ifeval"   # IFEval kept as a separate eval set; training IF uses custom generator
    out += ife
    cif = split_in_domain(make_custom_if((n_train + n_val + n_test) * 3, seed), n_train // 4, n_val // 4, n_test, seed)
    out += cif
    ood = make_custom_if(n_test, seed + 2, ood_templates=True, ood_constraints=True)
    out += [dict(e, split="test_template_ood") for e in dedup(ood)]
    rngm = random.Random(seed + 3)
    out += [dict(e, split="test_template_ood") for e in (from_gsm8k_row(r, rngm, ood=True) for r in
            _rows("openai/gsm8k", "main", "test", local_dir, "gsm8k_test.jsonl")[:n_test])]
    try:
        out += [dict(e, split="test_domain_ood") for e in (from_simpleqa_row(r) for r in _rows("basicv8vc/SimpleQA", None, "test", local_dir, "simpleqa.jsonl")[:simpleqa_n])]
    except Exception as ex:
        print("[data] SimpleQA unavailable:", ex)
    try:
        out += [dict(e, split="test_domain_ood") for e in (from_humaneval_row(r) for r in _rows("openai/openai_humaneval", None, "test", local_dir, "humaneval.jsonl")[:code_n])]
        out += [dict(e, split="test_domain_ood") for e in (from_mbpp_row(r) for r in _rows("google-research-datasets/mbpp", "full", "test", local_dir, "mbpp.jsonl")[:code_n])]
    except Exception as ex:
        print("[data] code sets unavailable:", ex)
    return out


def save_jsonl(exs, path):
    with open(path, "w") as f:
        for e in exs: f.write(json.dumps(e) + "\n")

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]
