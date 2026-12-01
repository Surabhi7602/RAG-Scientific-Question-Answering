"""SciFact conversion to the shared schema (no download: build() takes plain dicts)."""
from rag.data import scifact

CORPUS = {
    "10": {"title": "Vitamin D and bone", "text": "We study vitamin D."},
    "20": {"title": "Gut flora", "text": "Microbiome results."},
    "30": {"title": "Unrelated", "text": "Nothing here."},
}
QUERIES = {"1": "Vitamin D improves bone density.", "2": "Gut bacteria affect mood."}
QRELS = {"1": {"10"}, "2": {"20", "30", "999"}}  # 999 is not in the corpus


def test_one_chunk_per_abstract_with_title():
    chunks, _, _ = scifact.build(CORPUS, QUERIES, QRELS)
    assert [c.chunk_id for c in chunks] == ["scifact:10", "scifact:20", "scifact:30"]
    c = chunks[0]
    assert c.doc_id == "10" and c.kind == "abstract" and c.section_path == ""
    assert c.text == "Vitamin D and bone We study vitamin D."


def test_queries_are_unscoped_with_single_gold_set():
    chunks, queries, stats = scifact.build(CORPUS, QUERIES, QRELS)
    by_qid = {q.qid: q for q in queries}
    assert all(q.scope_doc_id is None and q.dataset == "scifact" for q in queries)
    assert by_qid["1"].gold == [frozenset({"scifact:10"})]
    assert by_qid["2"].gold == [frozenset({"scifact:20", "scifact:30"})]
    chunk_ids = {c.chunk_id for c in chunks}
    assert all(g <= chunk_ids for q in queries for g in q.gold)
    assert stats["qrels_missing_doc"] == 1
    assert stats["queries_answerable"] == 2


def test_query_without_qrels_is_not_answerable():
    _, queries, _ = scifact.build(CORPUS, {"3": "No judgments."}, {})
    assert queries[0].gold == [] and queries[0].meta["answerable"] is False
