"""Stratified question sample: majority answer type, proportional quotas, determinism."""
from collections import Counter

from rag.data.sample import question_type, read_qids, stratified_sample
from rag.schema import Query


def q(qid: str, *types: str) -> Query:
    return Query(qid, "qasper", "?", "p", [], {"answer_types": list(types)})


def corpus(**counts: int) -> list[Query]:
    return [q(f"{t}{i}", t) for t, n in counts.items() for i in range(n)]


def test_question_type_is_majority_and_ties_go_to_first():
    assert question_type(q("a", "extractive", "yes_no", "yes_no")) == "yes_no"
    assert question_type(q("b", "free_form", "extractive")) == "free_form"


def test_proportional_deterministic_and_in_split_order():
    queries = corpus(extractive=60, free_form=30, unanswerable=10)
    sample = stratified_sample(queries, 10, seed=1)
    assert Counter(map(question_type, sample)) == {"extractive": 6, "free_form": 3, "unanswerable": 1}
    assert [x.qid for x in sample] == [x.qid for x in stratified_sample(queries, 10, seed=1)]
    order = {x.qid: i for i, x in enumerate(queries)}
    assert [order[x.qid] for x in sample] == sorted(order[x.qid] for x in sample)


def test_rounding_goes_to_largest_remainder():
    # exact shares 2.0, 1.2, 0.8 -> 2, 1, 0 rounded down; the spare seat goes to yes_no (0.8)
    sample = stratified_sample(corpus(extractive=5, free_form=3, yes_no=2), 4)
    assert Counter(map(question_type, sample)) == {"extractive": 2, "free_form": 1, "yes_no": 1}


def test_asking_for_everything_returns_everything():
    queries = corpus(extractive=3, yes_no=2)
    assert stratified_sample(queries, 10) == queries


def test_read_qids_skips_comments_and_blanks(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("# header\nq1\n\n  q2  \n# more\n")
    assert read_qids(path) == ["q1", "q2"]
