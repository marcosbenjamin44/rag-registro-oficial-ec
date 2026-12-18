# From Pilot to Real Scale: a local RAG system over Ecuador's Registro Oficial

This repository holds the code, prompts, configuration, evaluation sets and per-query results of the article
*"From Pilot to Real Scale: Hidden Failures and the Cost of Evidence in a Local RAG System over Ecuadorian
Regulations"* (under review at *Frontiers in Artificial Intelligence*).

The system answers questions in Spanish about Ecuador's official gazette, the *Registro Oficial*. It cites its
sources and abstains when the evidence is insufficient. Everything runs on one consumer laptop, with no external
AI service: embeddings, hybrid retrieval, re-ranking, evidence selection and generation.

> **Status:** material of the revised manuscript (Frontiers in Artificial Intelligence, under review). It will be
> archived on Zenodo on acceptance under the reserved DOI below. Technical details referenced below are described in
> the article and its Supplementary Material.

## Contents

| Path | What it is |
|---|---|
| `ai/rag.py` | Retrieval, re-ranking, evidence selection (thresholds τ and ε, entity filter, optional LLM judge J) and generation. Every parameter is a constant at the top of the file. |
| `ai/ingest.py`, `ai/textproc.py`, `ai/ocr.py` | PDF extraction, OCR fallback, cleaning, chunking (≤ 600 words, ≤ 100-word sentence overlap) and indexing in Qdrant |
| `ai/build_bm25_collection.py` | Builds the corrected collection (BM25 sparse branch, IDF applied by Qdrant at query time) |
| `ai/api/` | FastAPI service and web interface |
| `ai/eval/` | Reference question set (15 queries) and its evaluator |
| `prompts/` | Verbatim copy of every prompt (see `prompts/INDEX.md`), extracted by `scripts/release/extract_prompts.py` |
| `scripts/download_ro_corpus.py` | Downloads the regular issues of the Registro Oficial from the official portal |
| `scripts/release/corpus_indexed.csv` | The 1162 indexed issues: number, date, chunks, pages, portal id and SHA-256 of each PDF |
| `scripts/ingest_batches.py` | Month-by-month ingestion of the expanded corpus |
| `scripts/k_sweep_run.py`, `tau_experiment.py`, `judge_frontier_experiment.py` | Experiments of the submitted manuscript, with their raw outputs |
| `scripts/revision/` | Experiments of the revision; per-query outputs in `scripts/revision/out/` |
| `anotacion/` | Annotation guide for the independent test set and the human evaluation (`GUIA_ANOTACION.md`, Spanish), the order in which the annotation scripts run (`FLUJO_TECNICO.md`), the freeze record of the test set with its SHA-256 (`CONGELADO.txt`) and its validation report (`test_set_informe.md`) |

## Requirements

- Python 3.12 and `pip install -r requirements.txt`. torch is the CPU build.
- [Ollama](https://ollama.com) with the following models. The digests are those used in the article:

  | Model | Role | Digest |
  |---|---|---|
  | `qwen2.5:7b` | generator, judge, synthetic questions | `845dbda0ea48` |
  | `bge-m3` | dense embeddings | `790764642607` |
  | `llama3.1:8b` | paraphrases of the synthetic set; generator comparison | `46e0c10c039e` |
  | `mistral:7b` | generator comparison | `6577803aa9a0` |
  | `qwen2.5:3b` | generator comparison | `357c53fb659c` |

  Ollama versions: 0.35.1 for the submitted manuscript. For the revision, 0.40.21 until 15 Dec 2026, 07:34, and
  0.40.22 after an automatic update. Retrieval ranks on the reference set are identical across both versions.
- Qdrant 1.19.0: `docker run -d --name qdrant -p 6333:6333 qdrant/qdrant:v1.19.0`
- Tesseract 5.4 with the Spanish model (`spa.traineddata`) in `ai/ocr/tessdata/`. Set its path in `ai/ocr.py`.
- Cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, commit `1427fd652930e4ba29e8149678df786c240d8825`.
  It is downloaded automatically from Hugging Face.
- Hardware used: laptop with an RTX 3070 Ti (8 GB) for Ollama; the cross-encoder runs on CPU.

## Rebuilding the corpus and the index

The PDFs are public documents and are not redistributed here.

```bash
python scripts/download_ro_corpus.py --start 2022-01 --end 2026-09   # PDFs/<year>/<month>/<uuid>.pdf
# check that each file matches the sha256 column of scripts/release/corpus_indexed.csv
RAG_SPARSE_MODE=tfidf python scripts/ingest_batches.py                # original collection (TF-IDF sparse branch)
python ai/build_bm25_collection.py                                    # corrected collection (BM25)
python scripts/revision/dump_corpus.py                                # local copy of the chunks used by the experiments
```

Notes:
- The 20 pilot issues (January 2026) were indexed first; `corpus_indexed.csv` lists them with their files.
- OCR of about 21 000 pages takes many hours. The extracted chunk text (`corpus_chunks.jsonl.gz`) and the OCR cache
  (`ocr_cache.json.gz`) are archived on Zenodo, so that the index can be rebuilt without OCR.

## Running the system

```bash
python ai/api/main.py          # http://127.0.0.1:8000 ; optional API_KEY environment variable
```

Environment variables:
- `RAG_SPARSE_MODE=tfidf|bm25` selects the original or the corrected collection.
- `RAG_JUDGE=rule|off` turns the LLM judge J on or off.
- `RAG_CITE_REPAIR=0|1` turns citation repair off or on.
- `RAG_EMBED_NUM_CTX` sets the context window of the embedding call (default 8192). Without it, Ollama truncates
  the input of `bge-m3` to 2048 tokens; the submitted index was built that way (350 of 58 864 chunks affected).
- `RAG_NUM_CTX` sets the context window. It defaults to 8192; 0 reproduces the Ollama default of the submitted
  runs.

The original system is `RAG_SPARSE_MODE=tfidf RAG_CITE_REPAIR=0 RAG_JUDGE=rule`; the corrected system uses the
defaults.

## Reproducing the results

Run every script from the repository root. Scripts that need the original system take the environment variables
above. `REV_TAG=corregido` writes the outputs of the corrected system with that suffix.

| Result in the article | Script | Output in `scripts/revision/out/` |
|---|---|---|
| End-to-end accuracy of the original and corrected systems and context truncation | `e2e_numctx.py`, `analyze_numctx.py` | `e2e_numctx_*.jsonl`, `e2e_numctx_summary.json`; `*_fuentes.jsonl` also keep the full answer and its sources |
| Candidate depth K with repetitions | `k_sweep_reps.py` | `k_sweep_reps*.jsonl` |
| Ablations of τ, ε, J and the entity filter; feasibility figure | `search_ablation.py`, `fig_feasibility.py` | `search_ablation*.json`, `feasibility.json` |
| Baselines, synthetic set, lexical-overlap strata | `baselines.py`, `analyze.py`, `compare.py`, `overlap_strata.py` | `baselines_*.jsonl`, `summary.json`, `compare.json` |
| Paraphrased set and lexical bias | `gen_paraphrase.py`, `compare_paraphrase.py` | `synthetic_paraphrased.json`, `compare_paraphrase.json` |
| Synthetic questions and their diversity | `gen_synthetic.py`, `diversity.py` | `synthetic_set.json`, `diversity.json` |
| Truncation in the cross-encoder and the generator | `diag_truncation.py`, `diag_trunc_real.py`, `diag_verify.py` | `diag_trunc_*.json`, `diag_verify.jsonl` |
| IDF audit and ingestion-time regression | `idf_audit.py`, `ingest_regression.py` | `idf_audit.json`, `ingest_regression.json` |
| Chunks per document and document-size bias | `doc_bias.py`, `fig_doc_bias.py` | `doc_bias.json`, `chunks_por_documento.csv` |
| Generator temperature sensitivity | `e2e_temp.py` | `e2e_temp.jsonl`, `e2e_temp_summary.json` |
| End-to-end comparison of complete retrieval variants (BM25-RAG) | `e2e_bm25rag.py` | `e2e_bm25rag.jsonl`, `e2e_bm25rag_summary.json` |
| Other generator models | `e2e_models.py`, `analyze_models.py` | `e2e_models.jsonl`, `e2e_models_summary.json` |
| Partial keyword recall and outcome of every run | `analyze_kw_partial.py` | `kw_partial.json` |
| Retrieval quality at intermediate corpus sizes (75 to 1162 issues) | `scale_curve.py`, `analyze_scale_curve.py` | `scale_curve.jsonl`, `scale_curve_summary.json` |
| Automatic citation metrics (generator comparison; original vs corrected system on the reference set) | `analyze_citations_auto.py` | `out/citations_auto.json` (= `out/citations_auto_models.json`), `out/citations_auto_ref.json`, `out/citations_auto_ref_resumen.md` |
| Manual check of 40 synthetic paraphrases (first author) and retrieval restricted to those that kept the intent | `compare_paraphrase_manual.py`, `compare_paraphrase_lib.py` | `out/validacion_parafrasis_manual.csv`, `out/compare_paraphrase_manual.json` |
| Independent test set: annotator packages, encoding repair of the received files, adjudication, validation, relevance pool, blind answer, citation and paraphrase-validation sheets | `build_lawyer_kit.py`, `fix_encoding_received.py`, `apply_adjudication.py`, `build_test_set.py`, `build_pool.py`, `build_answer_sheet.py`, `build_citation_sheet.py`, `build_paraphrase_sheet.py`, `run_testset_chain.sh` | `ai/eval/test_set.json` (100 queries), `anotacion/CONGELADO.txt` (SHA-256 of the frozen source sheet, 2026-12-16, before any run), `anotacion/test_set_informe.md`; blank graded-relevance sheet for the pool: `anotacion/pool/pool_relevancia_test.xlsx` (2,960 query–chunk pairs, system hidden) |
| Annotator agreement (Cohen's κ, Krippendorff's α); freezing the test set | `agreement.py`, `freeze_test_set.py` | — |
| Retrieval quality per method on the independent test set (MRR@10, Recall@5, paired differences) | `analyze_test_retrieval.py` | `out/test_retrieval_summary.json` |
| Test-set results with bootstrap CIs; keyword-based check of page-level relevance on the pool | `analyze_testset.py`, `score_human_eval.py`, `pool_silver.py` | `out/e2e_numctx_test_{original,corregido}_fuentes.jsonl` (5 seeds × 100 queries), `out/testset_summary.json`, `out/pool_runs.jsonl`, `out/pool_silver.json` |
| Max-passage re-ranking (cross-encoder over overlapping 512-token windows) on the reference, extended and paraphrased sets | `maxpassage.py`, `analyze_maxpassage.py` | `out/maxpassage.jsonl`, `out/maxpassage_para.jsonl`, `out/maxpassage_summary.json`, `out/maxpassage_resumen.md` |
| Chunk sizes of 200, 400 and 600 words on a 300-issue subcorpus (ranking quality and indexing cost) | `chunk_sizes.py`, `analyze_chunk_sizes.py` | `out/chunk_sizes.jsonl`, `out/chunk_sizes_build.json`, `out/chunk_sizes_summary.json`, `out/chunk_sizes_resumen.md` |
| Clean per-stage latency of the five retrieval variants and of generation (dedicated machine, 3 repetitions) | `latency_clean.py`, `run_after_testset.sh` | `out/latency_clean.jsonl`, `out/latency_clean_summary.json` |
| Blind expert grading of answers and citations: protocol, sheet builders and scorer (grading not completed for the revised manuscript) | `build_answer_sheet.py`, `build_citation_sheet.py`, `score_human_eval.py` | `anotacion/GUIA_ANOTACION.md` |

Each analysis script recomputes its tables from the `.jsonl` outputs without a GPU. The bootstrap confidence
intervals use 10 000 resamples with seed 13.

## Licenses

- Code: MIT (`LICENSE`).
- Evaluation sets, annotations, manifests and results: CC BY 4.0 (`LICENSE-DATA.md`).
- Passages of the Registro Oficial quoted in the outputs are official public documents.

## Citation

Zenodo archive (code snapshot, chunk text and OCR cache): reserved DOI 10.5281/zenodo.25292237 (resolves once the archive is published, on acceptance). The article reference will be added then.
