"""Build evaluation sets and cleaned RL and SFT data from the pinned raw files."""


import sys as _sys, pathlib as _pathlib
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / 'scripts/data') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'scripts/data'))
if str(_REPO_ROOT / 'src') not in _sys.path: _sys.path.insert(0, str(_REPO_ROOT / 'src'))
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from answers import final_answer, integer


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"
TOKENIZER = ROOT / "models/Qwen/Qwen2.5-Math-1.5B/tokenizer.json"
CONTEST_ID = re.compile(r"\b(20\d{2})\s+(aime(?:\s+(?:i{1,2}|[12])\b)?|amc\s*(?:10|12)\s*[ab]?)"
                        r"[\s#:/-]*(?:problems?[/\s#:-]*){0,2}(\d{1,2})\b", re.I)
TOKEN = re.compile(r"[\u3400-\u9fff]|[^\W\d_]+|\d+|[+*/=<>^_-]", re.UNICODE)
EMBEDDED_MEDIA = re.compile(r"\[asy\]|\\includegraphics|!\[[^]]*]\(|<image>|\[image\]", re.I)
TOPIC_RULES = {
    "geometry": r"\b(triangle|circle|quadrilateral|angle|polygon|tangent|radius|perimeter|parallel)\w*\b|三角形|角度|正方形|半径",
    "probability": r"\b(probability|random|expected value|dice|heads|tails)\b|概率|随机|期望",
    "combinatorics": r"\b(permutation|combination|arrangement|ways|subsets?|distinct arrangements?)\w*\b|排列|组合|种方法",
    "number_theory": r"\b(prime|divisor|divisible|remainder|modulo|factorization|gcd|lcm)\w*\b|质数|素数|余数|整除",
    "algebra": r"\b(equation|polynomial|roots?|inequality|function|sequence|logarithm)\w*\b|方程|数列|不等式|函数",
    "arithmetic": r"\b(percent|average|how much|price|dollars?|speed|hours?)\w*\b|百分|速度|平均",
}
TOPICS = [(name, re.compile(pattern, re.I)) for name, pattern in TOPIC_RULES.items()]


def rows(path, columns=None):
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".tmp")
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    partial.replace(path)


def report(name, result):
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{name}: {json.dumps(result, ensure_ascii=False)}", flush=True)


def clean_prompt(text):
    text = str(text or "").strip()
    text = re.sub(r"(?is)^Solve the following math problem step by step\.[^\n]*\n\s*", "", text)
    text = re.split(r'(?im)^\s*Remember to put your answer on its own line\b|^\s*让我们一步一步地思考。请以', text, maxsplit=1)[0]
    return text.strip()


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().translate(str.maketrans("−×÷", "-*/"))
    text = re.sub(r"\\(?:left|right|displaystyle|textstyle)\b|\\(?:,|;|!)", "", text)
    return TOKEN.findall(text)


def fingerprint(parts):
    return hashlib.sha256(" ".join(parts).encode()).hexdigest()


def contest_id(text):
    match = CONTEST_ID.search(str(text or "").replace("%20", " ").replace("_", " "))
    if not match:
        return None
    year, contest, problem = match.groups()
    contest = re.sub(r"[\s_]+", "", contest.casefold()).replace("aime1", "aimei").replace("aime2", "aimeii")
    return year, contest, int(problem)


def ngrams(parts):
    return set(zip(parts, parts[1:], parts[2:]))


class BenchmarkIndex:
    def __init__(self, benchmarks):
        self.exact = {}
        self.contest = {}
        self.entries = {}
        self.shingles = defaultdict(list)
        for row in benchmarks:
            uid = row["id"]
            parts = tokens(row["problem"])
            grams = ngrams(parts)
            self.exact[fingerprint(parts)] = uid
            competition = contest_id(row.get("source_ref"))
            if competition:
                self.contest[competition] = uid
            self.entries[uid] = parts, grams
            for gram in grams:
                self.shingles[gram].append(uid)

    def match(self, text, parts, key):
        if key in self.exact:
            return "eval_exact", self.exact[key]
        contest = contest_id(text)
        if contest in self.contest:
            return "eval_contest_id", self.contest[contest]
        grams = ngrams(parts)
        matches = Counter(uid for gram in grams for uid in self.shingles.get(gram, ()))
        for uid, shared in matches.most_common(12):
            other, other_grams = self.entries[uid]
            if shared < 5 or shared / max(1, min(len(grams), len(other_grams))) < 0.62:
                continue
            score = SequenceMatcher(None, parts, other, autojunk=False).ratio()
            containment = shared / max(1, min(len(grams), len(other_grams)))
            if score >= 0.83 or (shared >= 15 and containment >= 0.90 and score >= 0.67):
                return "eval_near", uid
        return None


def evaluation():
    sources = {
        "math500": (RAW / "HuggingFaceH4/MATH-500/test.jsonl",),
        "aime24": tuple((RAW / "HuggingFaceH4/aime_2024/data").glob("*.parquet")),
        "aime25": tuple(sorted((RAW / "opencompass/AIME2025").glob("*.jsonl"))),
        "amc23": tuple((RAW / "knoveleng/AMC-23/data").glob("*.parquet")),
        "gsm8k": tuple((RAW / "openai/gsm8k/main").glob("test-*.parquet")),
    }
    expected = {"math500": 500, "aime24": 30, "aime25": 30, "amc23": 40, "gsm8k": 1319}
    for name, paths in sources.items():
        records = []
        for path in paths:
            for number, row in enumerate(rows(path), 1):
                answer = str(row["answer"]).rsplit("####", 1)[-1].strip()
                if name in {"aime24", "aime25"}:
                    answer = integer(re.sub(r"\s*(?:\^\\circ|°)$", "", answer))
                problem = row.get("problem") or row.get("question")
                if not problem or answer is None:
                    raise ValueError(f"Incomplete {name} row {number}")
                records.append({
                    "id": f"{name}-{len(records) + 1:04}",
                    "problem": problem,
                    "answer": answer,
                    "answer_type": "integer" if integer(answer) is not None else "symbolic",
                    "source_ref": row.get("url") or (
                        f"2025_{path.stem.replace('aime2025-', 'AIME_')}_Problems/Problem_{number}"
                        if name == "aime25" else row.get("unique_id", "")),
                    "level": row.get("level"),
                    "topic": row.get("subject"),
                })
        if len(records) != expected[name]:
            raise ValueError(f"Expected {expected[name]} rows in {name}, got {len(records)}")
        write_jsonl(PROCESSED / f"eval/{name}.jsonl", records)
        yield from records


def problem_status(problem, parts, key, benchmarks):
    if len(parts) < 6:
        return "empty_or_short", None
    if EMBEDDED_MEDIA.search(problem):
        return "media_reference", None
    return benchmarks.match(problem, parts, key)


def blocked(stats, audit, uid, rejection):
    if not rejection:
        return False
    reason, reference = rejection
    stats[reason] += 1
    if reference:
        audit.append({"source_id": uid, "reason": reason, "benchmark_id": reference})
    return True


def features(records, tokenizer):
    for start in range(0, len(records), 512):
        batch = records[start:start + 512]
        encodings = tokenizer.encode_batch([r["problem"] for r in batch], add_special_tokens=False)
        for row, encoding in zip(batch, encodings):
            row["prompt_tokens"] = len(encoding.ids)
            row["length_bin"] = "<=96" if len(encoding.ids) <= 96 else "97-192" if len(encoding.ids) <= 192 else ">192"


def summary(records):
    sizes = sorted(row["prompt_tokens"] for row in records)
    return {
        "rows": len(records),
        "topic": dict(Counter(row["topic"] for row in records)),
        "language": dict(Counter(row["language"] for row in records)),
        "prompt_tokens_p50": sizes[len(sizes) // 2] if sizes else None,
        "prompt_tokens_p95": sizes[int(0.95 * len(sizes))] if sizes else None,
        "prompt_tokens_max": sizes[-1] if sizes else None,
    }


def topic(problem):
    return next((name for name, pattern in TOPICS if pattern.search(problem)), "other")


def stable_order(row, seed):
    return hashlib.sha256(f"{seed}:{row['id']}".encode()).digest()


def prepare_dapo(benchmark, tokenizer):
    source = RAW / "open-r1/DAPO-Math-17k-Processed"
    columns = ["prompt", "solution", "extra_info"]
    english = {row["extra_info"]["index"] for row in rows(next((source / "en").glob("*.parquet")), columns)}
    stats, audit, groups = Counter(), [], defaultdict(list)
    for row in rows(next((source / "all").glob("*.parquet")), columns):
        stats["input"] += 1
        uid = row["extra_info"]["index"]
        problem = clean_prompt(row["prompt"])
        parts = tokens(problem)
        key = fingerprint(parts)
        if blocked(stats, audit, uid, problem_status(problem, parts, key, benchmark)):
            continue
        answer = integer(row["solution"])
        if answer is None:
            stats["invalid_integer"] += 1
            continue
        groups[key].append({
            "id": f"dapo-{uid}", "fingerprint": key, "problem": problem,
            "answer": answer, "answer_type": "integer", "source": "dapo",
            "language": "en" if uid in english else "zh",
            "topic": topic(problem), "difficulty": None,
        })
    records = []
    for variants in groups.values():
        if len({row["answer"] for row in variants}) > 1:
            stats["conflicting_answer"] += len(variants)
            continue
        stats["duplicate"] += len(variants) - 1
        records.append(min(variants, key=lambda row: row["id"]))
    features(records, tokenizer)
    pool = [row for row in records if row["language"] == "en" and row["prompt_tokens"] <= 512]
    strata = defaultdict(list)
    for row in pool:
        strata[(row["topic"], row["length_bin"])].append(row)
    validation = []
    for stratum in strata.values():
        stratum.sort(key=lambda row: stable_order(row, 42))
        validation.extend(stratum[:round(len(stratum) * 0.03)])
    val_ids = {row["id"] for row in validation}
    train = sorted((row for row in pool if row["id"] not in val_ids), key=lambda row: stable_order(row, 1729))
    if len(train) < 4000 or not validation:
        raise ValueError("DAPO train or validation set is unexpectedly small")
    write_jsonl(PROCESSED / "rl/dapo_all_clean.jsonl", records)
    write_jsonl(PROCESSED / "rl/dapo_en_train_pool.jsonl", train)
    write_jsonl(PROCESSED / "rl/dapo_en_dev.jsonl", validation)
    write_jsonl(PROCESSED / "rl/dapo_probe_candidates.jsonl", train[:4000])
    write_jsonl(PROCESSED / "rl/dapo_smoke.jsonl", train[:128])
    write_jsonl(RESULTS / "dapo_eval_overlap.jsonl", audit)
    report("dapo_processing", {"filter_counts": dict(stats), "clean": summary(records),
                                "train": summary(train), "dev": summary(validation),
                                "probe_candidates": 4000, "smoke": 128, "prompt_token_cap": 512,
                                "dev_seed": 42, "candidate_seed": 1729})


@lru_cache(maxsize=50000)
def symbolic(text):
    from math_verify import LatexExtractionConfig, parse

    return tuple(parse(
        r"\boxed{" + text.strip("$") + "}", extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback", parsing_timeout=None,
    ))


def classified_answer(answer, parse_symbolic=True):
    answer = str(answer or "").strip()
    number = integer(answer)
    if number is not None:
        return number, "integer"
    if not answer or len(answer) > 240 or not re.search(r"\d", answer):
        return None, None
    if re.search(r"\\(?:text|begin|infty|tag)\b|[\u3400-\u9fff]|[A-Za-z]{15,}", answer):
        return None, None
    if not parse_symbolic or symbolic(answer):
        return answer, "symbolic"
    return None, None


def answer_key(text):
    number = integer(text)
    if number is not None:
        return "integer", number
    text = unicodedata.normalize("NFKC", text).strip("$")
    text = re.sub(r"\\(?:dfrac|tfrac)\b", r"\\frac", text)
    text = re.sub(r"\\(?:left|right|displaystyle)\b", "", text)
    return "symbolic", re.sub(r"\s+", "", text)


def prepare_openr1(benchmark, tokenizer):
    files = sorted((RAW / "open-r1/OpenR1-Math-220k/all").glob("train-*.parquet"))
    if len(files) != 20 or sum(pq.ParquetFile(p).metadata.num_rows for p in files) != 225129:
        raise ValueError("OpenR1 all requires all 20 shards and 225,129 rows")
    dapo = {row["fingerprint"] for row in rows(PROCESSED / "rl/dapo_all_clean.jsonl")}
    stats, audit, groups, conflicts = Counter(), [], {}, set()
    columns = ["problem", "answer", "problem_type", "question_type", "source", "uuid",
               "correctness_math_verify"]
    for path in files:
        before = stats["input"]
        for row in rows(path, columns):
            stats["input"] += 1
            uid, problem = row["uuid"], clean_prompt(row["problem"])
            parts = tokens(problem)
            key = fingerprint(parts)
            if blocked(stats, audit, uid, problem_status(problem, parts, key, benchmark)):
                continue
            if key in dapo:
                stats["dapo_duplicate"] += 1
                continue
            if re.search(r"proof|multiple.choice|mcq", str(row["question_type"]), re.I):
                stats["unsupported_question_type"] += 1
                continue
            answer, answer_type = classified_answer(row["answer"])
            if answer is None:
                stats["unsupported_answer"] += 1
                continue
            if key in conflicts:
                stats["conflicting_answer"] += 1
                continue
            if key in groups:
                if groups[key]["answer"] == answer:
                    stats["duplicate"] += 1
                else:
                    del groups[key]
                    conflicts.add(key)
                    stats["conflicting_answer"] += 2
                continue
            teacher_grades = [grade for grade in row["correctness_math_verify"] or [] if grade is not None]
            groups[key] = {
                "id": f"openr1-{uid}-{key[:16]}", "source_id": uid,
                "fingerprint": key, "problem": problem,
                "answer": answer, "answer_type": answer_type, "source": row["source"],
                "topic": row["problem_type"] or topic(problem),
                "language": "zh" if re.search(r"[\u3400-\u9fff]", problem) else "en_or_other",
                "teacher_verified_count": sum(teacher_grades),
                "teacher_sample_count": len(teacher_grades),
                "difficulty": None,
            }
        print(f"Scanned {path.name}: {stats['input'] - before:,} rows", flush=True)
    records = list(groups.values())
    features(records, tokenizer)
    write_jsonl(PROCESSED / "rl/openr1_clean.jsonl", records)
    write_jsonl(RESULTS / "openr1_eval_overlap.jsonl", audit)
    report("openr1_processing", {
        "filter_counts": dict(stats), "clean": summary(records),
        "answer_types": dict(Counter(row["answer_type"] for row in records)),
        "sources": dict(Counter(row["source"] for row in records)),
        "teacher_vote_distribution": dict(Counter(
            f"{row['teacher_verified_count']}/{row['teacher_sample_count']}" for row in records)),
        "shards": len(files),
    })


def prepare_sft(benchmark, tokenizer):
    import ijson

    blocked_dev = {row["fingerprint"] for row in rows(PROCESSED / "rl/dapo_en_dev.jsonl")}
    gold = {row["fingerprint"]: row["answer"] for row in rows(PROCESSED / "rl/openr1_clean.jsonl")}
    gold.update((row["fingerprint"], row["answer"]) for row in rows(PROCESSED / "rl/dapo_all_clean.jsonl"))
    stats, audit, selected = Counter(), [], {}
    for path in sorted((RAW / "qihoo360/Light-R1-SFTData").glob("stage*.json")):
        with path.open("rb") as handle:
            for number, row in enumerate(ijson.items(handle, "item"), 1):
                stats["input"] += 1
                if number % 10000 == 0:
                    print(f"Scanning {path.name}: {number:,} rows", flush=True)
                uid = f"light-r1-{path.stem}-{number:06}"
                messages = row.get("conversations") or []
                if [message.get("from") for message in messages] != ["user", "assistant"]:
                    stats["unsupported_messages"] += 1
                    continue
                problem, completion = (message["value"].strip() for message in messages)
                parts = tokens(problem)
                key = fingerprint(parts)
                if blocked(stats, audit, uid, problem_status(problem, parts, key, benchmark)):
                    continue
                if key in blocked_dev:
                    stats["dev_overlap"] += 1
                    continue
                if len(completion) > 32000 or not re.match(r"(?s)^<think>.+?</think>\s*\S", completion):
                    stats["trace_too_long_or_incomplete"] += 1
                    continue
                answer, answer_type = classified_answer(final_answer(completion), parse_symbolic=False)
                if answer is None:
                    stats["unsupported_answer"] += 1
                    continue
                gold_answer = gold.get(key)
                if gold_answer is not None and answer_key(answer) != answer_key(gold_answer):
                    stats["gold_normalization_mismatch"] += 1
                    continue
                prompt_tokens = len(tokenizer.encode(problem, add_special_tokens=False).ids)
                completion_tokens = len(tokenizer.encode(completion, add_special_tokens=False).ids)
                if prompt_tokens + completion_tokens > 4096:
                    stats["over_4096_tokens"] += 1
                    continue
                if key in selected:
                    stats["duplicate"] += 1
                    if selected[key]["completion_tokens"] <= completion_tokens:
                        continue
                selected[key] = {
                    "id": uid, "fingerprint": key, "answer": answer, "answer_type": answer_type,
                    "gold_match": gold_answer is not None,
                    "prompt": [{"role": "user", "content": problem}],
                    "completion": [{"role": "assistant", "content": completion}],
                    "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                }
        print(f"Scanned {path.name}: {number:,} rows", flush=True)
    if stats["input"] != 79439:
        raise ValueError(f"Light-R1 requires 79,439 rows, got {stats['input']}")
    records = list(selected.values())
    verified = sorted((row for row in records if row["gold_match"]), key=lambda row: stable_order(row, 907))
    write_jsonl(PROCESSED / "sft/light_r1_short_candidates.jsonl", records)
    write_jsonl(PROCESSED / "sft/light_r1_gold_matched.jsonl", verified)
    write_jsonl(RESULTS / "light_r1_eval_overlap.jsonl", audit)
    report("light_r1_processing", {"filter_counts": dict(stats), "short_candidates": len(records),
                                    "cross_source_gold_matched": len(verified), "token_cap": 4096})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["core", "openr1", "sft", "all"])
    args = parser.parse_args()
    benchmark_rows = list(evaluation())
    benchmark = BenchmarkIndex(benchmark_rows)
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    if args.stage in ("core", "all"):
        report("evaluation_inventory", dict(Counter(row["id"].rsplit("-", 1)[0] for row in benchmark_rows)))
        prepare_dapo(benchmark, tokenizer)
    if args.stage in ("openr1", "all"):
        prepare_openr1(benchmark, tokenizer)
    if args.stage in ("sft", "all"):
        prepare_sft(benchmark, tokenizer)


if __name__ == "__main__":
    main()
