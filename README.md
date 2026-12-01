# CS 6400 Group 6 — Hybrid RAG on QASPER and SciFact

BM25 + dense retrieval fused with RRF, cross-encoder reranking, and local LLM answer generation.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Data

### QASPER
Source: [allenai/qasper](https://huggingface.co/datasets/allenai/qasper) on Hugging Face. One command downloads it (cached by Hugging Face in `~/.cache/huggingface`) and builds the processed files; it is safe to re-run.
```bash
python scripts/prepare_data.py --dataset qasper            # dev(validation) + test (default)
```

Processed files land in `data/processed/qasper/`, per split:

| File | Contents |
|---|---|
| `{split}_chunks.jsonl` | One `Chunk` per paragraph or figure/table caption (see `src/rag/schema.py`) |
| `{split}_queries.jsonl` | One `Query` per question; `gold` is one list of chunk ids per annotator |
| `{split}_stats.json` | Counts (papers, chunks, queries, answerable queries, unmapped evidence) |

Notes on how gold evidence is mapped:
- `FLOAT SELECTED: ...` evidence maps to the figure/table caption chunk (`qasper:{paper}:f{i}`).
- Evidence that is only a section heading (about 4% of evidence) has no paragraph chunk and is dropped; it is counted in `evidence_unmapped`.
- Unanswerable annotations contribute no gold set. A query with `meta["answerable"] == False` has `gold == []`.
- If a paper repeats identical text, the first occurrence gets the gold mapping.

### SciFact
Source: the BEIR version on Hugging Face, [BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact) (corpus and queries) and [BeIR/scifact-qrels](https://huggingface.co/datasets/BeIR/scifact-qrels) (relevance judgments), both pinned to fixed commits.
```bash
python scripts/prepare_data.py --dataset scifact           # dev + test -> data/processed/scifact/
```
- BEIR's SciFact has no dev split, so **`dev` = BEIR train (809 claims)**, used for tuning, and **`test` = BEIR test (300 claims)**, used for final results.
- Each abstract (title + text) is one chunk, `scifact:{doc_id}`; the corpus (5,183 abstracts) is the same for both splits.
- Claims search the whole corpus (`scope_doc_id` is null). Judgments are binary, so `gold` holds a single set of relevant chunk ids.

## Running the systems
Rankings are saved to `runs/{dataset}/{system}/{split}_ranking.jsonl` (top 100 chunks per question, not in git) and scores to `results/{dataset}/{system}/{split}_metrics.json`.

```bash
python scripts/retrieve.py --dataset qasper --system bm25  --split dev
python scripts/retrieve.py --dataset qasper --system dense --split dev
python scripts/fuse.py     --dataset qasper --split dev                 # RRF of bm25 + dense -> rrf
python scripts/rerank.py   --dataset qasper --split dev --top-n 20      # rerank top 20 of rrf -> hybrid
python scripts/evaluate.py --dataset qasper --system hybrid --split dev
```

The top 5 chunks of a ranking are what the generator receives.

SciFact uses the same commands with `--dataset scifact` (dev and test). The reranker depth (`--top-n 20`) was chosen on SciFact dev by comparing 20, 50 and 100 (`runs/scifact/hybrid_top{20,50,100}`, `results/scifact/hybrid_top*/dev_metrics.json`); 20 was best or tied on every metric (nDCG@10 0.723 vs 0.717 at 50 and 0.713 at 100) and is 2.4x and 4.2x faster than 50 and 100. QASPER uses the same depth of 20 but was not tuned separately; the depth is fixed at 20 for both datasets.

### Ablation: dense with MaxP passage scoring
all-MiniLM-L6-v2 reads only 256 word pieces, which cuts 71% of SciFact abstracts (29% of their text) but only 3.9% of QASPER chunks (`scripts/token_lengths.py`). `src/rag/retrieval/dense_maxp.py::DenseMaxPRetriever` splits each chunk into passages that fit (whole sentences, one-sentence overlap), embeds each, and scores a chunk by its best passage (MaxP; Dai and Callan, 2019). Chunks, gold and evaluation are unchanged; main results stay on the plain `dense` baseline.
```bash
python scripts/retrieve.py --dataset scifact --system dense_maxp --split test
python scripts/fuse.py     --dataset scifact --split test --systems bm25 dense_maxp --name rrf_maxp
python scripts/rerank.py   --dataset scifact --split test --input rrf_maxp --name hybrid_maxp --top-n 20
```
Results: `results/{scifact,qasper}/{dense,rrf,hybrid}_maxp/`.

### Analysis scripts
| Script | What it produces |
|---|---|
| `scripts/check_beir_metrics.py --system S --split X` | Our SciFact metrics next to BEIR's `EvaluateRetrieval` (pytrec_eval); prints `MATCH` if they agree to 1e-4 |
| `scripts/significance.py --dataset D --split X --metric M` | Paired bootstrap (10,000 resamples) between every pair of systems -> `results/{D}/analysis/{X}_significance_{M}.json` |
| `scripts/significance.py --dataset qasper --split test --metric answer_f1 --qids-file configs/qasper_test_sample.txt` | The same test on generated answers (`answer_f1`, `answer_evidence_f1`), scored per question with the official script |
| `scripts/token_lengths.py --dataset D --split X` | Share of chunks longer than the dense (256) and cross-encoder (512) input limits -> `results/{D}/analysis/{X}_token_lengths.json` |
| `scripts/complementarity.py --dataset D --split X` | Whether BM25 and dense find gold evidence in their top 5 on different questions, and how RRF and hybrid do on each group -> `results/{D}/analysis/{X}_complementarity_k5.json` |
| `scripts/by_evidence_type.py --split X` | QASPER Recall@5/10 and MRR (and Answer/evidence F1 where answers exist) for questions whose gold evidence is text only, captions only, or both -> `results/qasper/analysis/{X}_by_evidence_type.json` |
| `scripts/show_examples.py` | Rule-selected QASPER test answers (hybrid wins, generation failures, retrieval failures) with cited chunks, papers and gold answers -> `results/qasper/analysis/test_examples.{md,json}` |

## Answer generation (QASPER)

The Windows SSH tunnel to Kepler3 exposes `google/gemma-3-27b-it` at `http://127.0.0.1:18000/v1`. Verify it with `curl.exe http://127.0.0.1:18000/v1/models`. Use `--base-url` or `VLLM_BASE_URL` for a different tunnel port. The default API key is `EMPTY`. For an authenticated endpoint, set `VLLM_API_KEY`.

Run from the repository root after installing the dependencies in an editable virtual environment. Prepare the QASPER data and rankings if those files are missing. Use the committed `configs/qasper_test_sample.txt` for all three systems.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python scripts/prepare_data.py --dataset qasper --splits dev test
foreach ($split in 'dev', 'test') {
    & $python scripts/retrieve.py --dataset qasper --system bm25 --split $split
    & $python scripts/retrieve.py --dataset qasper --system dense --split $split
    & $python scripts/fuse.py --dataset qasper --split $split
    & $python scripts/rerank.py --dataset qasper --split $split --top-n 20
}
```

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python scripts/generate.py --system hybrid --split dev --limit 20
if ($LASTEXITCODE -ne 0) { throw "Dev smoke test failed" }
# Inspect runs/qasper/hybrid/dev_answers_v1.jsonl before starting the test benchmark.
foreach ($system in 'bm25', 'dense', 'hybrid') {
    & $python scripts/evaluate.py --dataset qasper --system $system --split test --results-dir runs/verification
    if ($LASTEXITCODE -ne 0) { throw "Retrieval scoring failed for $system" }
    & $python scripts/generate.py --system $system --split test --qids-file configs/qasper_test_sample.txt
    if ($LASTEXITCODE -ne 0) { throw "Generation stopped for $system" }
    & $python scripts/evaluate_answers.py --system $system --split test --qids-file configs/qasper_test_sample.txt --require-complete
    if ($LASTEXITCODE -ne 0) { throw "Answer scoring failed for $system" }
}
```

- `configs/generation.yaml` sets the shared sampling parameters. The generator passes the question and up to five ranked chunks to the versioned prompt, and uses vLLM's chat token count to reserve room for the completion within 8,192 tokens.
- Run one generation command at a time with up to four workers. Requests time out after 60 seconds and transient errors get up to two retries. If the tunnel drops, restore it and repeat the same command. The generator resumes from saved answers and records exhausted requests in `runs/qasper/{system}/{split}_failures_{prompt_version}.jsonl`. To create a fresh run with the same rankings, move the old answer file out of the run directory first.
- The answer JSONL records the exact excerpts sent, retrieved and cited IDs, the raw reply, complete cited passages for scoring, token counts, settings, input hashes, and per-stage latency. End-to-end latency sums the saved retrieval stages, prompt token checks, and chat request time for each query.
- `scripts/evaluate_answers.py` writes metrics to `results/qasper/{system}/{split}_answer_metrics.json` and writes official predictions alongside the answer JSONL. It uses QASPER's existing scorer on the cited evidence. Retrieval `evidence_f1@5` scores the top five candidates before generation. `--require-complete` checks coverage before scoring the fixed sample.
- `scripts/reparse_answers.py --system S --split test` re-reads saved raw replies with the current parser (no model calls), then re-run `evaluate_answers.py`. It was used once to recover answers whose LaTeX backslashes (e.g. `\kappa`) had made the JSON reply unreadable.
- Answer metrics report `latency_ms.end_to_end.by_stage` (retrieval stages, `prompt_budget`, `generate`); retrieval metrics report `latency_ms.by_stage` the same way.

## Evaluation notes

### SciFact
Metrics are Recall@{1,5,10,100}, MRR and nDCG@10 (binary relevance, as in BEIR). There is one gold set per claim, so the best-annotator rule reduces to the usual definitions, and every metric matches BEIR's evaluator exactly (`scripts/check_beir_metrics.py`).

### Multiple annotators
A QASPER question can have several annotators, each with their own evidence (`Query.gold` holds one set of chunk ids per annotator, and annotators often pick different paragraphs). Use the **best-annotator rule** for every system:
- **Recall@K:** compute recall separately against each annotator's set, then take the maximum for the question.
- **MRR:** use the rank of the first retrieved chunk that is in any annotator's set.
- Annotators who said unanswerable are not in `gold`. Skip queries with `meta["answerable"] == False`.
- Do not use the union or intersection of annotators' evidence for the primary numbers.
- Verify against the official `qasper_evaluator.py` when it is added; it should take the best score across annotators for evidence F1.
