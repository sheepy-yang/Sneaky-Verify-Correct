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
            question = row.get("problem") or row.get("question")
            messages = row.get("messages") or []
            if not question:
                question = next((item["content"] for item in messages if item["role"] == "user"), None)
            answer = row.get("answer")
            solution = Solution((), str(answer).strip()) if answer is not None and str(answer).strip() else None
            if solution is None:
                work = row.get("solution") or "\n".join(item["content"] for item in messages if item["role"] == "assistant")
                solution = boxed_solution(work)
        if solution is not None and isinstance(question, str) and question.strip():
            yield Problem(f"{dataset}:{origin}:{index}", question, solution.answer)
