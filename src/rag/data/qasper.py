"""QASPER: load from Hugging Face, chunk papers, map gold evidence to chunk ids."""
from collections import Counter

from datasets import load_dataset

from rag.schema import Chunk, Query

HF_ID = "allenai/qasper"
# The main branch only has a loading script, which `datasets` >= 4 refuses to run.
# HF's auto-converted parquet branch works; pinned to a commit so everyone gets the same data.
HF_REVISION = "06806e4608976fc2fac0a090ac425d5b2b29caf4"
HF_SPLIT = {"train": "train", "dev": "validation", "test": "test"}
FLOAT_PREFIX = "FLOAT SELECTED: "


def _from_hf(r: dict) -> dict:
    """HF stores records column-wise (dict of lists); rebuild the row-wise shape of the original JSON."""
    ft, qas, figs = r["full_text"], r["qas"], r["figures_and_tables"]
    return {
        "title": r["title"],
        "abstract": r["abstract"],
        "full_text": [
            {"section_name": n, "paragraphs": p} for n, p in zip(ft["section_name"], ft["paragraphs"])
        ],
        "figures_and_tables": [
            {"caption": c, "file": f} for c, f in zip(figs["caption"], figs["file"])
        ],
        "qas": [
            {
                "question": qas["question"][i],
                "question_id": qas["question_id"][i],
                "answers": [{"answer": a} for a in qas["answers"][i]["answer"]],
            }
            for i in range(len(qas["question"]))
        ],
    }


def load_papers(split: str) -> dict[str, dict]:
    """Download (cached by HF) and return {paper_id: paper} for split in train|dev|test."""
    ds = load_dataset(HF_ID, revision=HF_REVISION, split=HF_SPLIT[split])
    return {r["id"]: _from_hf(r) for r in ds}


def _norm(text: str) -> str:
    return " ".join(text.split())


def chunk_paper(paper_id: str, paper: dict) -> list[Chunk]:
    """One chunk per non-empty paragraph, one per figure/table caption.

    Indices come from the raw file (empty paragraphs are skipped, not renumbered),
    so a chunk_id always points at the same position in the source.
    """
    chunks = []
    for s, section in enumerate(paper["full_text"]):
        path = section["section_name"] or ""
        for p, text in enumerate(section["paragraphs"]):
            if text.strip():
                chunks.append(Chunk(f"qasper:{paper_id}:s{s}:p{p}", paper_id, text, path, "paragraph"))
    for i, fig in enumerate(paper["figures_and_tables"]):
        if fig["caption"].strip():
            chunks.append(Chunk(f"qasper:{paper_id}:f{i}", paper_id, fig["caption"], "", "float"))
    return chunks


def build(papers: dict) -> tuple[list[Chunk], list[Query], dict]:
    chunks: list[Chunk] = []
    queries: list[Query] = []
    stats: Counter = Counter()

    for paper_id, paper in papers.items():
        paper_chunks = chunk_paper(paper_id, paper)
        chunks.extend(paper_chunks)

        # Evidence is stored as text, so map text -> chunk_id. If a paper repeats the
        # same text, the first occurrence wins (keeps gold sets small and deterministic).
        by_text: dict[str, str] = {}
        for c in paper_chunks:
            key = _norm(c.text)
            if key in by_text:
                stats["duplicate_chunk_text"] += 1
            by_text.setdefault(key, c.chunk_id)

        for qa in paper["qas"]:
            gold: list[frozenset[str]] = []
            answer_types: list[str] = []
            for ann in qa["answers"]:
                a = ann["answer"]
                if a["unanswerable"]:
                    answer_types.append("unanswerable")
                    continue
                answer_types.append(
                    "yes_no" if a["yes_no"] is not None
                    else "extractive" if a["extractive_spans"] else "free_form"
                )
                ids = set()
                for ev in a["evidence"]:
                    key = _norm(ev.removeprefix(FLOAT_PREFIX))
                    if key in by_text:
                        ids.add(by_text[key])
                    else:
                        stats["evidence_unmapped"] += 1  # in QASPER these are section headings
                    stats["evidence_total"] += 1
                if ids:
                    gold.append(frozenset(ids))
                else:
                    stats["annotation_without_gold"] += 1

            queries.append(Query(
                qid=qa["question_id"],
                dataset="qasper",
                text=qa["question"],
                scope_doc_id=paper_id,
                gold=gold,
                meta={"answer_types": answer_types, "answerable": bool(gold)},
            ))

    stats["papers"] = len(papers)
    stats["chunks"] = len(chunks)
    stats["queries"] = len(queries)
    stats["queries_answerable"] = sum(q.meta["answerable"] for q in queries)
    return chunks, queries, dict(stats)
