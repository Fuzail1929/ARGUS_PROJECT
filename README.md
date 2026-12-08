# ARGUS: Fine-Tuning Small Language Models for Reliable RBI/SEBI Regulatory Question Answering

Dual Degree Project, Wadhwani School of Data Science and AI, IIT Madras.
Student: Mohd Fuzail (CH22B080). Guide: Prof. Nandan Sudarsanam.

A small open model (Qwen3.5-4B), fine-tuned with LoRA on a purpose-built benchmark of Reserve Bank of India and SEBI regulations, learns to answer only from the supplied passages, quote its evidence word for word, and say `INSUFFICIENT EVIDENCE` when the source is silent.

| Metric (105 held-out questions) | Base Qwen3.5-4B | Fine-tuned |
|---|---:|---:|
| Composite reliability score (90% CI) | 80.5 (76.7–84.6) | **94.8** (92.3–97.2) |
| Declines unanswerable questions | 53% | **100%** |
| Evidence quotes verbatim | 90% | **96%** |
| Numeric recall | 52% | **87%** |
| Answer F1 | 0.34 | **0.57** |

The midterm report and slides are in [`docs/midterm/`](docs/midterm/).

## Repository layout

| Path | Contents |
|---|---|
| [`rbi_sebi_qa_benchmark/`](rbi_sebi_qa_benchmark/) | The benchmark: 2,000 Q&A pairs, document-level train/val/test splits, and the 105-question evaluation set with retrieved passages and a distractor document. See its README. |
| [`scraper/regscrape.py`](scraper/regscrape.py) | Scraper that built the ~9,300-document RBI/SEBI corpus. |
| [`benchmark_tools/qa_manual.py`](benchmark_tools/qa_manual.py) | Authoring workflow (`next` / `add` / `status`) that validates every entry: verbatim evidence, Y/N lead, length, multi-hop sources, absent terms for unanswerable questions. |
| [`eval/make_split.py`](eval/make_split.py) | Document-level splits and the evaluation set. |
| [`eval/build_sft.py`](eval/build_sft.py) | Builds chat-format fine-tuning data: BM25 context with forced evidence chunks and one distractor document. |
| [`eval/finetune_kaggle.ipynb`](eval/finetune_kaggle.ipynb) | Kaggle T4 notebook: LoRA fine-tuning (Unsloth), answer-only loss, base and fine-tuned evaluation. |
| [`eval/run_eval.py`](eval/run_eval.py), [`eval/run_all.sh`](eval/run_all.sh) | Local zero-shot evaluation (MLX, Apple silicon). |
| [`eval/score.py`](eval/score.py) | Reliability scorer (v2): abstention, false refusal, quote check, numeric recall and hallucination, F1, composite, bootstrap CI. [`score_v1.py`](eval/score_v1.py) is the earlier version kept for comparison (see report, Section 5.4). |
| [`eval/results/`](eval/results/) | Model outputs on the evaluation set and the training log; scores in [`eval/scores.json`](eval/scores.json). |
| [`docs/midterm/`](docs/midterm/) | Midterm report (PDF and LaTeX source), slides (PDF and PPTX) and the scripts that generate every figure. |

## Reproducing

```bash
pip install -r requirements.txt rank_bm25 matplotlib python-pptx
python eval/score.py                    # rescore saved outputs -> eval/scores.json
python docs/midterm/make_figures.py     # regenerate figures
```

The scripts expect the benchmark under `data/qa/` (copy `rbi_sebi_qa_benchmark/` there) and the corpus at `data/corpus_full.jsonl.gz`. The corpus (about 54 MB) and the trained LoRA adapter (about 100 MB) are not stored in this repository; they are available on request.

## Notes

- Benchmark entries were written by an AI assistant (Claude) from source passages and accepted only after automatic checks; they have not been human-reviewed. See the benchmark README for limitations.
- Answers are correct as of each source document's date, not current law.
