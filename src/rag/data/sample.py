"""Stratified question sample for answer generation (proposal: 300 QASPER test questions).

Each question is labelled with the answer type most of its annotators gave (extractive, free_form,
yes_no or unanswerable; a tie goes to the type listed first), and every type gets a share of the
sample proportional to its share of the split. Unanswerable questions are included, since the
official Answer F1 scores them too (the model should then answer "Unanswerable").
"""
import random
from collections import Counter, defaultdict

from rag.schema import Query


def question_type(q: Query) -> str:
    types = q.meta["answer_types"]
    counts = Counter(types)
    top = max(counts.values())
    return next(t for t in types if counts[t] == top)


def stratified_sample(queries: list[Query], n: int, seed: int = 42) -> list[Query]:
    """n questions, split across answer types in proportion (largest remainder), in split order."""
    groups: dict[str, list[Query]] = defaultdict(list)
    for q in queries:
        groups[question_type(q)].append(q)
    if n >= len(queries):
        return list(queries)
    exact = {t: n * len(g) / len(queries) for t, g in groups.items()}
    quota = {t: int(x) for t, x in exact.items()}
    # hand out the seats lost to rounding down, largest remainder first (ties by type name)
    for t in sorted(exact, key=lambda t: (-(exact[t] - quota[t]), t))[: n - sum(quota.values())]:
        quota[t] += 1
    rng = random.Random(seed)
    chosen = {q.qid for t in sorted(groups) for q in rng.sample(groups[t], quota[t])}
    return [q for q in queries if q.qid in chosen]


def read_qids(path) -> list[str]:
    """One question id per line; blank lines and lines starting with # are skipped."""
    with open(path, encoding="utf-8") as f:
        return [s for line in f if (s := line.strip()) and not s.startswith("#")]
