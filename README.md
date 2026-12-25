
# VAIDH – Legal AI Assistant

**Applied AI Developer Assignment | Exploration Lab, IIT Kanpur**

VAIDH is a unified legal document processing and analysis workspace. It combines multilingual document extraction, OCR, legal information retrieval, reranking, meeting intelligence, and system-level testing.

The project is organized into five tasks and provides a Streamlit interface for inspecting results and interacting with the implemented modules.

---

## 1. Project Objectives

The system addresses five key requirements:

1. Extract structured information from legal PDFs, including scanned and multilingual documents.
2. Retrieve relevant legal documents using lexical, semantic, hybrid, and graph-based approaches.
3. Improve retrieval ranking using learned reranking models.
4. Classify meeting transcript segments and generate structured meeting minutes.
5. Validate document authorization, client isolation, version handling, failure handling, and basic performance.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| PDF processing | PyMuPDF, pypdf |
| OCR | Tesseract, pytesseract |
| Data processing | Pandas, NumPy |
| Lexical retrieval | BM25 |
| Dense retrieval | Sentence Transformers |
| Vector search | FAISS |
| Hybrid retrieval | Reciprocal Rank Fusion |
| Graph processing | NetworkX |
| Reranking | Scikit-learn |
| Meeting classification | PyTorch, Transformers |
| Evaluation | Recall@5, MRR@5, Macro-F1 |

## 3. Project Structure

```text
vaidh_project/
│
├── src/
│   └── vaidh/
│       ├── __init__.py
│       ├── app.py
│       └── documents.py
│
├── scripts/
│   ├── audit_inputs.py
│   ├── process_documents.py
│   ├── task2_bm25.py
│   ├── task2_dense.py
│   ├── task2_hybrid.py
│   ├── task2_knowledge_graph.py
│   ├── prepare_reranker_pairs.py
│   ├── train_reranker.py
│   ├── evaluate_reranker.py
│   ├── task4_train_classifier.py
│   ├── task4_generate_minutes.py
│   └── task5_system_tests.py
│
├── artifacts/
│   ├── task1/
│   ├── task2/
│   ├── task3/
│   ├── task4/
│   └── task5/
│
├── requirements.txt
└── README.md
```

The `Applied_AI_Student_Pack` directory contains the assignment datasets and should be placed alongside `vaidh_project` in the starter workspace.

## 4. Environment Setup

### Prerequisites

- Python 3.12
- Tesseract OCR installed and available in PATH
- English and Hindi Tesseract language data
- Git (optional)

### Create and activate the virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Verify Tesseract

```powershell
tesseract --version
tesseract --list-langs
```

Expected language availability includes:

```text
eng
hin
osd
```

## 5. Task 1 – Document Processing and OCR

### Objective

Extract text and metadata from legal PDF documents, support scanned documents through OCR, identify duplicate documents, and flag uncertain extraction records for manual review.

### Implementation

- PDF extraction using PyMuPDF.
- Native text extraction where available.
- Tesseract OCR fallback for scanned pages.
- English and Hindi OCR support.
- SHA-256 hashing for duplicate detection.
- Extraction metadata including document ID, version, page, language, visibility, and extraction method.
- Manual-review flags for records requiring attention.
- Character Error Rate (CER) evaluation on controlled OCR examples.

### Execution

```powershell
.\.venv\Scripts\python.exe scripts\audit_inputs.py --pack ../Applied_AI_Student_Pack

.\.venv\Scripts\python.exe scripts\process_documents.py --pack ../Applied_AI_Student_Pack
```

### Results

- 9 extraction records processed.
- English controlled OCR CER: 0.00%.
- Hindi controlled OCR CER: approximately 1.30%.
- Intentional duplicate Hindi statute detected through matching SHA-256 hashes.
- One Hindi statute page flagged for manual review.

### Generated artifacts

- `artifacts/task1/document_extractions.jsonl`
- `artifacts/task1/duplicate_report.json`
- `artifacts/task1/ocr_metrics.json`
- `artifacts/task1/task1_summary.json`

## 6. Task 2 – Legal Information Retrieval

### Objective

Retrieve relevant legal documents for a given legal query and compare different retrieval approaches.

### Dataset preparation

- 244 legal document records.
- 450-word passage chunks.
- 80-word overlap.
- 2,779 generated passages.
- 10 evaluation queries.

### Retrieval approaches

**A. BM25 Retrieval**

Lexical retrieval based on query-term frequency and inverse document frequency.

**B. Dense Retrieval**

Uses `sentence-transformers/all-MiniLM-L6-v2` to generate 384-dimensional embeddings. FAISS performs similarity search using normalized embeddings.

**C. Hybrid Retrieval**

Combines BM25 and dense rankings using Reciprocal Rank Fusion (RRF), with a fusion constant of 60.

**D. Knowledge Graph**

Uses NetworkX to represent legal documents and citation relationships and examines graph-assisted ranking.

### Execution

```powershell
.\.venv\Scripts\python.exe scripts\task2_bm25.py

.\.venv\Scripts\python.exe scripts\task2_dense.py

.\.venv\Scripts\python.exe scripts\task2_hybrid.py

.\.venv\Scripts\python.exe scripts\task2_knowledge_graph.py
```

### Retrieval evaluation

| Method | Recall@5 | MRR@5 |
|---|---:|---:|
| BM25 | 1.00 | 0.9500 |
| Dense | 0.95 | 0.7783 |
| Hybrid | 0.95 | 0.8500 |
| Graph OFF | 0.95 | 0.8500 |
| Graph ON | 0.95 | 0.7333 |

### Observations

BM25 achieved the strongest overall ranking performance on the current evaluation set. Hybrid retrieval combined lexical and semantic signals but did not outperform BM25 on this small benchmark.

The graph experiment demonstrated document and citation relationship representation, but graph-assisted ranking did not improve MRR@5. Further evidence-path validation and graph refinement would be required before treating it as a complete evidence-reasoning system.

## 7. Task 3 – Learning to Rank and Reranking

### Objective

Train and evaluate reranking models to improve the ordering of retrieved legal documents.

### Implementation

- Prepared query-passage training pairs.
- Manually reviewed the generated training pairs.
- Used a seven-query training split and three-query validation split.
- Compared two feature configurations.

**Configuration A**

- Query embedding.
- Passage embedding.
- Absolute embedding difference.
- Element-wise embedding product.

**Configuration B**

- Query embedding.
- Passage embedding.

A Logistic Regression classifier was trained using fixed MiniLM embeddings.

### Execution

```powershell
.\.venv\Scripts\python.exe scripts\prepare_reranker_pairs.py

.\.venv\Scripts\python.exe scripts\train_reranker.py

.\.venv\Scripts\python.exe scripts\evaluate_reranker.py
```

The generated review CSV must be manually checked before training. The training pipeline uses `reranker_pairs_checked.csv`; generating draft pairs alone does not complete the review process.

### Results

| Configuration | Validation MRR@5 |
|---|---:|
| A | 0.6111 |
| B | 0.5278 |

Public evaluation:

| Method | Recall@5 | MRR@5 |
|---|---:|---:|
| Hybrid baseline | 1.00 | 0.8500 |
| Configuration A | 1.00 | 0.6283 |
| Configuration B | 1.00 | 0.5900 |

Configuration A performed better than Configuration B on validation and was the stronger learned reranker. However, the hybrid baseline retained the highest public MRR@5.

The evaluation used the saved top-five hybrid candidates rather than reranking the entire corpus.

## 8. Task 4 – Meeting Intelligence

### Objective

Classify meeting transcript segments into structured categories and generate meeting minutes.

### Dataset

- Training: 80 meetings and 3,893 spans.
- Development: 10 meetings and 316 spans.
- Public evaluation: 10 meetings and 337 spans.
- 12 classification labels.

### Implementation

Two approaches were compared:

1. Frozen MiniLM encoder with a Logistic Regression classifier.
2. Contextual fine-tuning using a classifier trained with PyTorch and class-weighted CrossEntropy loss.

The fine-tuned model used a maximum sequence length of 192, batch size 16, three epochs, and AdamW optimization.

### Execution

```powershell
.\.venv\Scripts\python.exe scripts\task4_train_classifier.py

.\.venv\Scripts\python.exe scripts\task4_generate_minutes.py
```

### Classification results

| Model | Dev Macro-F1 | Public Macro-F1 |
|---|---:|---:|
| Frozen encoder baseline | 0.1886 | 0.2257 |
| Contextual fine-tuned model | 0.7999 | 0.8031 |

### Generated outputs

- `artifacts/task4/best_contextual_classifier.pt`
- `artifacts/task4/task4_classifier_report.json`
- `artifacts/task4/client_a_structured_minutes.json`
- `artifacts/task4/client_a_structured_minutes.md`

The generated minutes contain predicted labels for facts, legal references, decisions, recommendations, action items, deadlines, and other meeting information.

**Important limitation:** The generated minutes are draft outputs and require human review. The public classification Macro-F1 is a segment-classification metric, not a measure of end-to-end minutes accuracy.

## 9. Task 5 – System Testing and Reliability

### Objective

Validate basic document access controls, client isolation, version comparison, failure handling, and lookup performance.

### Implementation

- Client-specific document indexes.
- Shared-document access for both clients.
- Private-document separation.
- Exact document ID and version ID authorization checks.
- SHA-256-based version comparison.
- Unified text diff for document changes.
- Unknown-client and missing-version handling.
- Simulated missing-file failure.
- Lookup benchmark comparing linear filtering with indexed lookup.
- Python allocation measurement using `tracemalloc`.

### Execution

```powershell
.\.venv\Scripts\python.exe scripts\task5_system_tests.py
```

### Results

- Client A index: 7 records.
- Client B index: 6 records.
- Client isolation checks passed.
- Document-level authorization checks passed.
- Failure-handling tests passed.
- Version comparison identified the correction to a date in Matter A's response while the payment reference remained unchanged.

The benchmark is a small local lookup experiment. Its measured speed ratio may vary between runs. Memory measurement represents peak traced Python allocations, not total process memory.

### Security limitation

These tests validate the implemented local authorization functions. They do not establish production-grade authentication, database-level tenant isolation, concurrency safety, or deployment security.

## 10. Streamlit Application

Launch the interface from the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/vaidh/app.py
```

The application includes:

- Dashboard.
- Task 1 document processing and OCR.
- Task 2 retrieval evaluation.
- Legal Search Assistant.
- Task 3 reranking results.
- Task 4 meeting intelligence.
- Task 5 system testing.
- Artifact Explorer.
- About VAIDH.

The interactive Legal Search Assistant currently uses the BM25 retrieval implementation. The separate Task 2 experiment scripts evaluate BM25, dense, hybrid, and graph-based approaches.

## 11. Limitations and Future Improvements

1. Expand the legal retrieval evaluation set and include more diverse queries.
2. Improve hybrid fusion and candidate generation.
3. Complete graph evidence-path validation with passage-level support.
4. Explore stronger cross-encoder reranking models.
5. Improve meeting-minutes generation and reduce confusion between decisions, recommendations, and action items.
6. Add production-grade authentication, persistent tenant isolation, and access-control enforcement.
7. Add broader automated tests for corrupted files, concurrent requests, and end-to-end latency.

## 12. Conclusion

VAIDH integrates document processing, OCR, legal information retrieval, reranking, meeting intelligence, and system testing into a single application.

The experiments demonstrate successful multilingual extraction, competitive lexical retrieval, learned reranking comparisons, improved contextual meeting classification, and basic client-isolation testing.

The project also documents the limitations observed during evaluation, distinguishing experimental results from production-ready capabilities.
