"""Answer F1 and evidence F1 of generated answers, scored by QASPER's official script
(rag/eval/qasper_official.py, vendored unchanged).

The official script compares evidence as text, so each cited chunk is passed as its text, and a
caption gets back the "FLOAT SELECTED: " prefix that the gold uses for table and figure evidence.
Every question in qids counts, unanswerable ones included; a question with no generated answer
scores 0, as in the official script. Evidence F1 here is over the chunks the model cites, not the
top-k it was given (that is evidence_f1@5 in the retrieval metrics).
"""
import numpy as np

from rag.data.qasper import FLOAT_PREFIX
from rag.eval import qasper_official
from rag.eval.metrics import latency_breakdown, latency_stats


def official_prediction(record: dict) -> dict:
    """An answer record (see rag/generation/answer.py) in the official script's format."""
    evidence = [FLOAT_PREFIX + p["text"] if p["kind"] == "float" else p["text"]
                for p in record["provenance"]]
    return {"answer": record["answer"], "evidence": evidence}


def answer_f1_per_question(records: list[dict], gold: dict) -> dict[str, float]:
    """Best-reference token F1 per question, as the official script computes it (0 if unanswered)."""
    by_qid = {r["qid"]: r["answer"] for r in records}
    return {qid: max((qasper_official.token_f1_score(by_qid[qid], ref["answer"]) for ref in refs),
                     default=0.0) if qid in by_qid else 0.0
            for qid, refs in gold.items()}


def evidence_f1_per_question(records: list[dict], gold: dict) -> dict[str, float]:
    """Best-reference evidence F1 per question over the cited chunks, as the official script
    computes it (0 if unanswered)."""
    by_qid = {r["qid"]: official_prediction(r)["evidence"] for r in records}
    return {qid: max(qasper_official.paragraph_f1_score(by_qid[qid], ref["evidence"]) for ref in refs)
            if qid in by_qid else 0.0
            for qid, refs in gold.items()}


def score_answers(records: list[dict], papers: dict, qids: list[str],
                  text_evidence_only: bool = False) -> dict:
    """Official Answer F1 (overall and by answer type) and evidence F1 over qids, plus how the
    model replied and how long it took."""
    gold_all = qasper_official.get_answers_and_evidence(papers, text_evidence_only)
    gold = {qid: gold_all[qid] for qid in qids}
    records = [r for r in records if r["qid"] in gold]
    out = qasper_official.evaluate(gold, {r["qid"]: official_prediction(r) for r in records})
    out["questions"] = len(gold)
    if records:
        out["replies"] = {
            "valid_json": float(np.mean([r["parsed_json"] for r in records])),
            "answered_unanswerable": float(np.mean([r["answer"] == "Unanswerable" for r in records])),
            "mean_cited_chunks": float(np.mean([len(r["cited"]) for r in records])),
            "truncated_chunks": int(sum(r["truncated_chunks"] for r in records)),
        }
        out["latency_ms"] = {
            "generate": latency_stats([r["latency_ms"]["generate"] for r in records]),
            # retrieval (every stage of the system) + prompt token check + generation, with
            # each stage broken out under end_to_end.by_stage
            "end_to_end": latency_breakdown([r["latency_ms"] for r in records]),
        }
    return out
