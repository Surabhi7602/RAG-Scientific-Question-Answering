"""Answer F1 and evidence F1 through the official script, on a hand-made paper in QASPER's format.
Expected values are worked out by hand."""
import pytest

from rag.eval import qasper_official
from rag.eval.answers import answer_f1_per_question, evidence_f1_per_question, score_answers


def ann(**fields) -> dict:
    answer = {"unanswerable": False, "extractive_spans": [], "yes_no": None, "free_form_answer": "",
              "evidence": [], "highlighted_evidence": []}
    return {"answer": {**answer, **fields}}


PAPERS = {"P": {"qas": [
    {"question_id": "yes", "question": "Is BLEU used?",
     "answers": [ann(yes_no=True, evidence=["Para one."])]},
    {"question_id": "none", "question": "Who funded it?", "answers": [ann(unanswerable=True)]},
    {"question_id": "span", "question": "Which corpus?", "answers": [
        ann(extractive_spans=["the Europarl corpus"], evidence=["FLOAT SELECTED: Table 1: BLEU."]),
        ann(free_form_answer="Europarl data", evidence=["Para one."]),
    ]},
]}}
QIDS = ["yes", "none", "span"]
PARA = {"chunk_id": "qasper:P:s0:p0", "kind": "paragraph", "text": "Para one."}
CAPTION = {"chunk_id": "qasper:P:f0", "kind": "float", "text": "Table 1: BLEU."}


def rec(qid: str, answer: str, *provenance: dict) -> dict:
    return {"qid": qid, "answer": answer, "provenance": list(provenance),
            "cited": [p["chunk_id"] for p in provenance], "parsed_json": True,
            "truncated_chunks": 0, "latency_ms": {"bm25": 1.0, "generate": 9.0}}


PERFECT = [rec("yes", "Yes", PARA), rec("none", "Unanswerable"), rec("span", "Europarl corpus", CAPTION)]


def test_perfect_answers_and_caption_evidence():
    m = score_answers(PERFECT, PAPERS, QIDS)
    assert m["Answer F1"] == 1.0  # "the" is dropped by the official normalization
    # the caption only matches gold once the "FLOAT SELECTED: " prefix is restored
    assert m["Evidence F1"] == 1.0
    assert m["Answer F1 by type"] == {"extractive": 1.0, "abstractive": 0.0, "boolean": 1.0, "none": 1.0}
    assert m["Missing predictions"] == 0 and m["questions"] == 3
    assert m["latency_ms"]["end_to_end"]["mean"] == 10.0
    assert m["replies"]["answered_unanswerable"] == pytest.approx(1 / 3)


def test_missing_answers_score_zero():
    m = score_answers(PERFECT[:1], PAPERS, QIDS)
    assert m["Answer F1"] == pytest.approx(1 / 3) and m["Missing predictions"] == 2


def test_partial_answer_takes_best_reference():
    # "Europarl" vs "europarl corpus" and vs "europarl data": precision 1, recall 1/2 -> F1 2/3
    records = [rec("span", "Europarl", PARA)]
    m = score_answers(records, PAPERS, ["span"])
    assert m["Answer F1"] == pytest.approx(2 / 3)
    assert m["Evidence F1"] == 1.0  # PARA matches the second annotator's evidence


def test_per_question_scores_average_to_official():
    records = [rec("yes", "No"), rec("span", "Europarl")]
    gold = qasper_official.get_answers_and_evidence(PAPERS, False)
    per_q = answer_f1_per_question(records, gold)
    assert per_q == pytest.approx({"yes": 0.0, "none": 0.0, "span": 2 / 3})
    assert sum(per_q.values()) / 3 == pytest.approx(score_answers(records, PAPERS, QIDS)["Answer F1"])


def test_per_question_evidence_f1_averages_to_official():
    records = [rec("yes", "Yes", PARA), rec("span", "Europarl", PARA, CAPTION)]
    gold = qasper_official.get_answers_and_evidence(PAPERS, False)
    per_q = evidence_f1_per_question(records, gold)
    # span: two cited chunks, each annotator's gold is one of them -> precision 1/2, recall 1 -> 2/3
    assert per_q == pytest.approx({"yes": 1.0, "none": 0.0, "span": 2 / 3})
    assert sum(per_q.values()) / 3 == pytest.approx(score_answers(records, PAPERS, QIDS)["Evidence F1"])
