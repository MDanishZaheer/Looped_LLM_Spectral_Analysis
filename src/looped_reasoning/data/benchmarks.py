"""Pinned benchmark inputs and reproducible, question-grouped partitions."""

import hashlib
import re
from dataclasses import dataclass, replace


DATASETS = {
    "gsm8k": ("openai/gsm8k", "main", "740312add88f781978c0658806c59bc2815b9866"),
    "svamp": ("ChilleD/SVAMP", None, "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef"),
    "math500": ("HuggingFaceH4/MATH-500", None, "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
}

PROMPT = (
    "Solve the following math problem. Show your reasoning and end with "
    "a single final answer in \\boxed{{...}}.\n\nProblem:\n{question}"
)
BASE_PROMPT = PROMPT + "\n\nSolution:\n"


@dataclass(frozen=True)
class Question:
    benchmark: str
    source_split: str
    source_id: str
    group: str
    question: str
    answer: str
    split: str = ""
    gradient: bool = False

    @property
    def uid(self) -> str:
        return f"{self.benchmark}/{self.source_split}/{self.source_id}"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def read_question(benchmark, source_split, index, row):
    if benchmark == "gsm8k":
        text = row["question"]
        _, marker, answer = row["answer"].rpartition("####")
        if not marker:
            raise ValueError(f"GSM8K {source_split}/{index} has no reference answer marker.")
        group_text = text
    elif benchmark == "svamp":
        text = f"{row['Body'].strip()} {row['Question'].strip()}"
        answer = str(row["Answer"])
        # Keep variants sharing a story, including number changes, in one partition.
        group_text = re.sub(r"\d+(?:[.,]\d+)*", "#", row["Body"])
    else:
        text = row["problem"]
        answer = row["answer"]
        group_text = text
    if not text.strip() or not answer.strip() or not group_text.strip():
        raise ValueError(f"Empty question, answer, or group in {benchmark}/{source_split}/{index}.")
    return Question(benchmark, source_split, str(index), digest(normalized(group_text)), text.strip(), answer.strip())


def load_benchmarks():
    from datasets import load_dataset

    sources = {}
    for benchmark, (repo, config, revision) in DATASETS.items():
        dataset = load_dataset(repo, name=config, revision=revision)
        splits = ("test",) if benchmark == "math500" else ("train", "test")
        sources[benchmark] = {
            split: [read_question(benchmark, split, index, row) for index, row in enumerate(dataset[split])]
            for split in splits
        }
    return sources


def select_questions(sources, counts, seed, gradients):
    test_texts = {
        normalized(row.question) for benchmark in sources.values() for row in benchmark["test"]
    }
    selected = []
    seen_texts = set()
    for benchmark, source in sources.items():
        holdout_groups = {row.group for row in source["test"]}
        development = [
            row for row in source.get("train", [])
            if row.group not in holdout_groups and normalized(row.question) not in test_texts
        ]
        validation_groups = {
            row.group for row in development
            if int(digest(f"{seed}/validation/{row.group}")[:8], 16) % 5 == 0
        }
        pools = {
            "fit": [row for row in development if row.group not in validation_groups],
            "validation": [row for row in development if row.group in validation_groups],
            "test": source["test"],
            "transfer": source["test"],
        }
        for split, limit in counts[benchmark].items():
            ranking = sorted(pools[split], key=lambda row: digest(f"{seed}/sample/{row.uid}"))
            taken = []
            for row in ranking:
                text = normalized(row.question)
                if text in seen_texts:
                    continue
                seen_texts.add(text)
                taken.append(replace(row, split=split))
                if len(taken) == limit:
                    break
            if len(taken) != limit:
                raise ValueError(f"{benchmark}/{split} has {len(taken)} eligible questions, expected {limit}.")
            selected.extend(taken)

    # Choose gradients from evaluation questions without using answers or labels.
    gradient_ids = set()
    for benchmark in sources:
        candidates = [
            row for row in selected if row.benchmark == benchmark and row.split in ("test", "transfer")
        ]
        ranked = sorted(candidates, key=lambda row: digest(f"{seed}/gradient/{row.uid}"))
        gradient_ids.update(row.uid for row in ranked[:gradients])
    return [replace(row, gradient=row.uid in gradient_ids) for row in selected]
