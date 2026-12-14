"""Build compact completion targets for the two frozen evaluation protocols."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from answers import box_contents, integer
from badcase_analysis import classify_sample, records
from freeze_clean_pool import exact_unigram_normalize, stem_normalize
from math_grader import extract_strict_symbolic, grade_integer_response
from prepare import contest_id, fingerprint, tokens
from stopping import BOXED_1SHOT_PROMPT, DAPO_1SHOT_PROMPT, find_earliest_text_stop, render_prompt

DATA = ROOT / "data/processed"
OUTPUT = DATA / "sft/coldstart_sft_2400.jsonl"
MANIFEST = ROOT / "configs/sft_coldstart_manifest.json"
PRIORITY = re.compile(r"\b(?:function|equation|polynomial|derivative|integral|limit|simplify|algebra)\b"
                      r"|\\(?:sin|cos|tan|log|ln|int|lim)\b|[fg]\(x\)", re.I)
THRESHOLDS = dict(raw=.72, word3=.72, char3=.72, stem=.70, exact_numbers=.78)
TEMPLATES = dict(boxed=BOXED_1SHOT_PROMPT, integer=DAPO_1SHOT_PROMPT)


def holdout():
    paths = [DATA / "rl/dapo_en_dev.jsonl", *sorted((DATA / "eval").glob("*.jsonl"))]
    rows = [r for p in paths for r in records(p)]
    if len(paths) != 6 or len(rows) != 2305:
        raise ValueError("Expected six evaluation splits with 2,305 questions")
    return rows


def neighbors(problems, refs):
    texts = problems + [r["problem"] for r in refs]
    pattern = r"(?u)\\[a-z]+|\w+|[+*/=<>^]"
    methods = [
        ("raw", lambda s: re.sub(r"\d+", " NUM ", s.casefold()),
         dict(ngram_range=(1, 2), token_pattern=r"(?u)\\[a-z]+|\w+|[+*/=<>^-]")),
        ("word3", lambda s: " ".join(tokens(s)), dict(ngram_range=(3, 3), token_pattern=r"\S+")),
        ("char3", exact_unigram_normalize, dict(ngram_range=(3, 3), analyzer="char")),
        ("stem", stem_normalize, dict(ngram_range=(1, 2), token_pattern=pattern)),
        ("exact_numbers", exact_unigram_normalize, dict(token_pattern=r"(?u)\\[a-z]+|[a-z]{2,}|\d+")),
    ]
    hits = set()
    stats = {}
    n = len(problems)
    for key, normalize, kwargs in methods:
        mat = TfidfVectorizer(sublinear_tf=True, **kwargs).fit_transform(map(normalize, texts))
        index = mat[n:].T.tocsr()
        best = np.concatenate([(mat[i:min(n, i + 128)] @ index).max(axis=1).toarray().ravel()
                               for i in range(0, n, 128)])
        found = np.flatnonzero(best >= THRESHOLDS[key])
        hits.update(found.tolist())
        stats[key] = dict(excluded=len(found), max_cosine=round(float(best.max()), 6))
    return hits, stats


def keys(problem):
    return fingerprint(tokens(problem)), exact_unigram_normalize(problem)


def disjoint(rows, refs, rejected):
    held = [set(col) for col in zip(*(keys(r["problem"]) for r in refs))]
    rl = [set(col) for col in zip(*(keys(r["problem"]) for r in records(DATA / "rl/dapo_en_train_pool.jsonl")))]
    contests = {contest_id(r.get(key)) for r in refs for key in ("source_ref", "problem")} - {None}
    seen = set(), set()
    for r in rows:
        p = r["problem"]
        fp, normalized = keys(p)
        if fp in held[0] or normalized in held[1]:
            rejected["held_exact"] += 1
        elif contest_id(p) in contests:
            rejected["held_contest"] += 1
        elif fp in rl[0] or normalized in rl[1]:
            rejected["rl_overlap"] += 1
        elif fp in seen[0] or normalized in seen[1]:
            rejected["duplicate"] += 1
        else:
            seen[0].add(fp)
            seen[1].add(normalized)
            yield r


def valid_target(target, mode, answer):
    reason = "answer_line" if mode == "integer" else "boxed_line"
    if find_earliest_text_stop(target, mode) != (reason, len(target)):
        return False
    # Check text symptoms before giving credit for the known reference.
    if classify_sample(dict(text=target, correct=False, status="parsed")) != "wrong_math_reasoning":
        return False
    if mode == "integer":
        return grade_integer_response(target, answer)["correct"]
    return extract_strict_symbolic(target) == (answer, "parsed_box")


def example(row, tok, rejected):
    p, a = row["problem"], row["answer"]
    mode = "integer" if row["answer_type"] == "integer" else "boxed"
    body = row["solution"]
    # Some source prompts include the answer key, forum markup or a worked solution.
    if re.search(r"(?i)\\(?:boxed|fbox|includegraphics)|<image>|https?://|"
                 r"\[/?(?:[biu]|asy|url|img|quote|size|color|hide|math)\b[=\]]|"
                 r"(?m:^\s*(?:p\d+|(?:problem|question)\s*\d+)\s*[.:]|^\s*(?:#+\s*)?"
                 r"(?:solutions?|answers?|proof|example\s*\d+|scoring|hint)\b|^\s*\|.*\|)|"
                 r"\b(?:scoring|answer key|marking scheme|evaluator|solution manual)\b|"
                 r"\b(?:answer|solution|proof|explanation|hint|verification|soln)\s*\d*\s*[.:]|"
                 r"\b(?:therefore|hence|thus|consequently|we obtain|we get|as shown in the figure)\b", p):
        rejected["prompt_artifacts"] += 1
        return
    box = r"\boxed{" + a + "}"
    if (not row["gold_match"] or box_contents(body) != [a] or box not in body
            or extract_strict_symbolic(body) != (a, "parsed_box")):
        rejected["ambiguous_source"] += 1
        return
    if re.search(r"(?i)<[/|]?think|<\||```|\b(?:problem|question)\s*:|[\x00-\x08\x0b-\x1f]"
                 r"|[\u3400-\u9fff]|\b(?:un)?translat\w*\b|line breaks|original text"
                 r"|(?m:^\s*(?:final +)?answer:)", p + "\n" + body):
        rejected["non_solution_text"] += 1
        return
    if re.search(r"(?i)\b(?:incorrect|mistake|recheck|error|recalculat\w*|miscalculation|inconsistent|discrepancy)\b", body):
        rejected["self_correction"] += 1
        return
    # Remove a stand-alone closing display. Keep inline calculations without the box.
    body = re.sub(r"\n\s*(?:\\\[|\$\$)?\s*" + re.escape(box) + r"\s*(?:\\\]|\$\$)?[. ]*$", "", body)
    prefix, _, last = body.rpartition("\n\n")
    if prefix and box in last and len(last) < 160 and re.match(r"(?i)(?:thus|therefore|hence|the answer)\b", last):
        body = prefix
    body = body.replace(box, a).strip()
    if mode == "integer":
        a = integer(a)
    end = f"Answer: {a}" if mode == "integer" else f"Final Answer: {box}"
    prompt, target = render_prompt(TEMPLATES[mode], p), f" {body}\n{end}\n"
    nprompt, ntarget = [len(tok.encode(s, add_special_tokens=False).ids) for s in (prompt, target)]
    if not (64 <= ntarget <= 640 and nprompt + ntarget <= 1536):
        rejected["length"] += 1
    elif not valid_target(target, mode, a):
        rejected["protocol_or_repetition"] += 1
    else:
        return dict(id="sft-" + row["id"], source_id=row["id"], protocol=mode,
                    answer_type=row["answer_type"], problem=p, answer=a, prompt=prompt, target=target,
                    prompt_tokens=nprompt, target_tokens=ntarget)


def rank(row):
    return sha256(f"42:{row['id']}".encode()).digest()


def build():
    refs = holdout()
    tok = Tokenizer.from_file(str(ROOT / "models/Qwen/Qwen3-4B-Base/tokenizer.json"))
    rejected = Counter(held_exact=0, held_contest=0)
    rows = []
    with (DATA / "sft/light_r1_gold_matched.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            r["problem"] = r.pop("prompt")[0]["content"]
            r["solution"] = r.pop("completion")[0]["content"].partition("</think>")[2].strip()
            rows.append(r)
    candidates = list(disjoint(sorted(rows, key=rank), refs, rejected))
    blocked, screening = neighbors([r["problem"] for r in candidates], refs)
    rejected["held_near"] = len(blocked)
    pool = {"integer": [], "boxed": []}
    for i, r in enumerate(candidates):
        if i not in blocked and (item := example(r, tok, rejected)):
            pool[item["protocol"]].append(item)
    pool["boxed"].sort(key=lambda r: not PRIORITY.search(r["problem"]))
    # Refit IDF on the actual export and replace any newly detected neighbors.
    while True:
        selected = sorted(pool["boxed"][:1200] + pool["integer"][:1200], key=rank)
        if len(selected) != 2400:
            raise ValueError({k: len(v) for k, v in pool.items()})
        hits, final = neighbors([r["problem"] for r in selected], refs)
        if not hits:
            break
        bad = {selected[i]["id"] for i in hits}
        rejected["refit_near"] += len(bad)
        pool = {k: [r for r in group if r["id"] not in bad] for k, group in pool.items()}

    stats = dict(seed=42, source_rows=len(rows), rejected=rejected, holdout_rows=len(refs),
                 thresholds=THRESHOLDS, screening=screening, final_check=final,
                 eligible={k: len(v) for k, v in pool.items()}, selected=len(selected),
                 target_tokens=sum(r["target_tokens"] for r in selected))
    for field in ("protocol", "answer_type"):
        stats[field] = Counter(r[field] for r in selected)
    for field in ("prompt_tokens", "target_tokens"):
        values = [r[field] for r in selected]
        stats[field + "_distribution"] = {f"p{p}": round(float(np.percentile(values, p)), 2) for p in (50, 90, 99)}
        stats[field + "_distribution"]["max"] = max(values)
    OUTPUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf8", newline="\n")
    MANIFEST.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8", newline="\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    build()
