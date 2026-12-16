import re

from .data import Problem, arithmetic_cases, boxed_solution, equivalent, read_rows
from .protocol import Solution


def diagnosis_anchor_pairs(seed):
    cases = iter(arithmetic_cases(512, seed, "train"))
    return zip(cases, cases)


def normalize_final(answer):
    answer = answer.strip()
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", answer):
        return answer.replace(",", "")
    return answer


def final_correct(answer, problem):
    return bool(equivalent(normalize_final(answer), normalize_final(problem.gold)))


def _parquet_rows(path):
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError as exc:
        raise ValueError("Install pyarrow to read MATH/NuminaMath-TIR Parquet files: pip install pyarrow") from exc
    files = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No Parquet files in {path}")
    for file in files:
        reader = ParquetFile(file)
        for batch in reader.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                yield file.stem, row


def _numina_question(row):
    return row.get("problem") or row.get("question") or next(
        (item["content"] for item in row.get("messages") or [] if item["role"] == "user"), None)


def benchmark_questions(dataset, path):
    if dataset in ("math", "numina"):
        questions = (row["problem"] if dataset == "math" else _numina_question(row) for _, row in _parquet_rows(path))
    else:
        field = {"hsg": "Question", "processbench": "problem", "gsm8k": "question"}[dataset]
        questions = (row[field] for row in read_rows(path))
    count = 0
    for question in questions:
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Invalid benchmark question in {path}")
        count += 1
        yield question
    if not count:
        raise ValueError(f"Empty benchmark file: {path}")


def problems_from(dataset, path):
    if dataset == "native":
        for index, row in enumerate(read_rows(path), 1):
            gold = row.get("gold") if row.get("gold") is not None else (row.get("reference") or {}).get("answer")
            if gold is None or not str(gold).strip() or not isinstance(row.get("question"), str) or not row["question"].strip():
                raise ValueError(f"native training row {index} needs question and gold (or reference.answer)")
            yield Problem(str(row.get("id", f"native:{index}")), row["question"], str(gold))
        return
    if dataset == "gsm8k":
        rows = (("gsm8k", row) for row in read_rows(path))
    elif dataset in ("math", "numina"):
        rows = _parquet_rows(path)
    else:
        raise ValueError(f"Unsupported problem dataset: {dataset}")
    for index, (origin, row) in enumerate(rows, 1):
        if dataset == "gsm8k":
            work, delimiter, answer = row["answer"].rpartition("####")
            steps = tuple(line.strip() for line in work.splitlines() if line.strip())
            if not delimiter or not steps or not answer.strip():
                raise ValueError(f"Invalid GSM8K record {index} in {path}")
            solution = Solution(steps, normalize_final(answer))
            question = row["question"]
        elif dataset == "math":
            solution = boxed_solution(row["solution"])
            question = row["problem"]
        else:
            question = _numina_question(row)
            messages = row.get("messages") or []
            answer = row.get("answer")
            solution = Solution((), str(answer).strip()) if answer is not None and str(answer).strip() else None
            if solution is None:
                work = row.get("solution") or "\n".join(item["content"] for item in messages if item["role"] == "assistant")
                solution = boxed_solution(work)
        if solution is not None and isinstance(question, str) and question.strip():
            yield Problem(f"{dataset}:{origin}:{index}", question, solution.answer)
