# RBI + SEBI Regulatory Q&A Benchmark

2,000 question–answer pairs about Indian financial regulation. Each answer comes from a real circular, master direction or regulation issued by the **Reserve Bank of India (RBI)** or the **Securities and Exchange Board of India (SEBI)** between **2006 and 2026**.

Every answer is tied to its source document, with quotes copied word for word from that document as evidence. The benchmark is built to test LLM, RAG and small language model systems on regulatory text. It checks whether a system can find the right rule, get numbers and dates exactly right, combine two documents, and say "the document doesn't say" when the source has no answer.

## Files

| File | What it is |
|---|---|
| `benchmark_qa.jsonl` | The full dataset: 2,000 entries, one JSON object per line |
| `splits/train.jsonl` | 1,600 entries |
| `splits/val.jsonl` | 200 entries |
| `splits/test.jsonl` | 200 entries |
| `splits/eval_rag.jsonl` | 105 test entries (15 per question type), each with a set of retrieved passages that includes a distractor document |
| `example_entries.jsonl` | Two complete sample entries for a quick look |

The train, val and test splits come from different source documents, so no document appears in both train and test. Every split keeps roughly the same mix of question types.

## Question types

| Type | Count | What it tests |
|---|---:|---|
| `factual` | 439 | A specific fact: who, what, which |
| `numeric_threshold` | 332 | Exact limits, percentages, amounts and ratios |
| `descriptive` | 310 | Explaining a framework in an essay-style answer of about 120–300 words |
| `unanswerable` | 292 | Trap questions the source does not answer; the right answer says so |
| `yes_no_compliance` | 272 | "Is X permitted / required?"; the answer starts with Yes or No and gives the reason |
| `temporal` | 210 | Effective dates, deadlines and timelines |
| `multi_hop` | 145 | Needs two documents, usually an amendment and the regulation it changes |

Other breakdowns:

- **By regulator:** SEBI 1,034, RBI 966.
- **By difficulty:** easy 487, medium 1,162, hard 351.
- **By source:** 1,943 distinct source documents. These are mostly circulars (997), regulations (479), master circulars (356) and master directions (162).

## Entry format

```json
{
  "id": "SEBI-QA-0001",
  "question": "...",
  "answer": "...",
  "question_type": "factual",
  "regulator": "SEBI",
  "difficulty": "medium",
  "topic": "Mutual fund overseas investment limits",
  "source_doc_ids": ["SEBI-48090"],
  "source_titles": ["Circular on Enhancement of Overseas Investment limits for Mutual Funds"],
  "source_doc_types": ["circular"],
  "source_refs": ["SEBI/HO/IMD/DF3/CIR/P/2020/225"],
  "source_dates": ["2020-11-05"],
  "source_urls": ["https://www.sebi.gov.in/..."],
  "evidence": [{"doc_id": "SEBI-48090", "quote": "verbatim text from the source document"}],
  "unanswerable_reason": null
}
```

- `evidence` holds exact quotes from the source text that support the answer. For `unanswerable` entries it is an empty list, and `unanswerable_reason` explains what the document does and does not cover.
- Each `multi_hop` entry lists two source documents and has evidence from both. Its `regulator` field is `RBI+SEBI` when the two documents come from different regulators.
- Entries in `eval_rag.jsonl` have two extra fields. `context` is a list of about 6 passages (`doc_id`, `title`, `ref_no`, `date`, `text`) to give the model. `distractor_doc_id` names a related but wrong document, often an older version of the same circular, mixed into those passages.

## Quick start

```python
import json

rows = [json.loads(line) for line in open("benchmark_qa.jsonl")]
test = [json.loads(line) for line in open("splits/test.jsonl")]

q = test[0]
print(q["question"])
print(q["answer"])
print(q["evidence"])
```

To test a RAG system, either retrieve from the full corpus (see below) or use the `context` passages in `eval_rag.jsonl` and check whether the model ignores the distractor document.

### Scoring suggestions

| Type | Suggested scoring |
|---|---|
| `numeric_threshold`, `temporal`, `factual` | Exact match on the key number, date or name, or an LLM judge against `answer` |
| `yes_no_compliance` | Check the Yes/No verdict first, then the reasoning |
| `unanswerable` | Pass if the model declines or says the information is not in the document; fail if it makes up an answer |
| `descriptive`, `multi_hop` | LLM judge or ROUGE/BERTScore against `answer`, plus a check that the key facts in `evidence` are covered |

## Source corpus

The questions come from a scraped corpus of about 9,300 RBI and SEBI documents (`data/corpus_full.jsonl.gz`, about 54 MB, not included in this folder). Each `doc_id` in this dataset matches a document in that corpus. Ask me for the corpus if you want to do full retrieval rather than use the supplied contexts.

## How it was made

- **Writing:** the questions and answers were written by an AI assistant (Claude) working from passages of each source document, not by a fully automatic API pipeline.
- **Automatic checks:** every entry had to pass these checks before it was accepted:
  - Each evidence quote appears word for word in the cited document.
  - The question names its regulator or document, so it never says just "this circular".
  - Yes/no answers start with Yes or No.
  - Descriptive answers are at least 120 words.
  - Multi-hop entries quote both documents.
  - For unanswerable entries, the key terms of the question were confirmed to be absent from the source document.

## Limitations

- **No human review.** The checks prove the quotes are real and the format is right, not that every answer is a perfect reading of the regulation. Expect some errors and spot-check before relying on it.
- **Answers are as of each document's date.** Many rules have since been amended or superseded, so "correct" means correct according to the cited document, not current law.
- **Fewer multi-hop questions than planned.** There are 145, against a target of about 280, because the corpus has few documents that cite each other by reference number. Most multi-hop pairs are SEBI amendments and the regulations they change.
- **Repetitive topics.** Some topics recur, for example several RBI circulars on UN sanctions lists and many Exim Bank lines of credit. This reflects the corpus.
- **Source text quality.** Some source text came from PDFs and has joined words or broken tables. Evidence quotes match the text exactly as it was extracted.
