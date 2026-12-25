
import json
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
from scripts.task2_bm25 import BM25, tokenize, load_jsonl


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.documents import process_uploaded_pdf
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

st.set_page_config(
    page_title="VAIDH | Legal AI Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        return {"error": str(error)}


def load_jsonl(path):
    records = []
    try:
        with open(path, "r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    records.append(json.loads(line))
    except Exception:
        pass
    return records


def find_files(folder, extensions=None):
    if not folder.exists():
        return []

    files = [
        path for path in folder.rglob("*")
        if path.is_file()
    ]

    if extensions:
        files = [
            path for path in files
            if path.suffix.lower() in extensions
        ]

    return sorted(files)


def show_json_file(path):
    data = load_json(path)

    if isinstance(data, (dict, list)):
        st.json(data)
    else:
        st.write(data)


def show_artifact_folder(task_name):
    folder = ARTIFACTS_DIR / task_name

    if not folder.exists():
        st.warning(f"No artifact directory found for {task_name}.")
        return

    files = find_files(folder)

    if not files:
        st.info("No generated artifacts found yet.")
        return

    selected = st.selectbox(
        "Select an artifact",
        files,
        format_func=lambda path: str(path.relative_to(PROJECT_ROOT)),
        key=f"artifact_{task_name}",
    )

    if selected.suffix.lower() == ".json":
        show_json_file(selected)

    elif selected.suffix.lower() == ".jsonl":
        records = load_jsonl(selected)
        if records:
            st.dataframe(pd.DataFrame(records), use_container_width=True)
        else:
            st.info("No readable JSONL records found.")

    elif selected.suffix.lower() == ".csv":
        try:
            df = pd.read_csv(selected)
            st.dataframe(df, use_container_width=True)
        except Exception as error:
            st.error(str(error))

    elif selected.suffix.lower() == ".md":
        st.markdown(selected.read_text(encoding="utf-8"))

    elif selected.suffix.lower() == ".txt":
        st.text(selected.read_text(encoding="utf-8"))

    else:
        st.info(f"Preview is not available for {selected.name}.")
        st.caption(f"File size: {selected.stat().st_size:,} bytes")


def task_heading(number, title, description):
    st.title(f"Task {number}: {title}")
    st.write(description)
    st.divider()


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------

st.sidebar.title("⚖️ VAIDH")
st.sidebar.caption("Legal AI Assistant")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Task 1 – Document Processing",
        "Task 2 – Legal Retrieval",
        "Legal Search Assistant",
        "Task 3 – Reranking",
        "Task 4 – Meeting Intelligence",
        "Task 5 – System Testing",
        "Artifact Explorer",
        "About VAIDH",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Exploration Lab | IIT Kanpur")


# ---------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------

if page == "Dashboard":

    st.title("VAIDH – Legal AI Assistant")
    st.subheader("Intelligent Legal Document Processing and Analysis")

    st.write(
        "A unified workspace for legal document processing, "
        "information retrieval, reranking, meeting intelligence "
        "and system-level validation."
    )

    st.divider()

    st.subheader("Project Modules")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Core Tasks", "5")
        st.info("Document processing and OCR")

    with col2:
        st.metric("Retrieval Approaches", "4")
        st.info("BM25, Dense, Hybrid and Graph")

    with col3:
        st.metric("Meeting Labels", "12")
        st.info("Structured meeting classification")

    st.divider()

    st.subheader("Module Overview")

    modules = [
        ("Task 1", "Document Processing", "PDF extraction, OCR and duplicate detection."),
        ("Task 2", "Legal Retrieval", "BM25, dense search, hybrid retrieval and graph."),
        ("Task 3", "Reranking", "Learning-to-rank and passage ranking."),
        ("Task 4", "Meeting Intelligence", "Meeting classification and minutes generation."),
        ("Task 5", "System Testing", "Access control, version comparison and testing."),
    ]

    for number, title, description in modules:
        with st.container(border=True):
            st.markdown(f"### {number} – {title}")
            st.write(description)

    st.divider()

    st.subheader("Generated Artifacts")

    if ARTIFACTS_DIR.exists():
        for task in range(1, 6):
            folder = ARTIFACTS_DIR / f"task{task}"
            count = len(find_files(folder))
            st.write(f"**Task {task}:** {count} generated files")
    else:
        st.warning("Artifacts directory not found.")


# ---------------------------------------------------------
# TASK 1 – DOCUMENT PROCESSING
# ---------------------------------------------------------

elif page == "Task 1 – Document Processing":

    task_heading(
        1,
        "Document Processing and OCR",
        "Explore extracted document records, OCR metrics and duplicate detection results.",
    )
    
    
    # -----------------------------------------------------
    # INTERACTIVE PDF UPLOAD AND PROCESSING
    # -----------------------------------------------------

    st.subheader("Upload and Process a Legal PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
        key="legal_pdf_upload",
    )

    col1, col2 = st.columns(2)

    with col1:
        upload_language = st.selectbox(
            "Document language",
            ["en", "hi"],
            format_func=lambda x: "English" if x == "en" else "Hindi",
        )

    with col2:
        extraction_mode = st.selectbox(
            "Extraction mode",
            ["auto", "ocr"],
            format_func=lambda x: (
                "Automatic (native text with OCR fallback)"
                if x == "auto"
                else "OCR only"
            ),
        )

    if uploaded_file is not None:
        st.info(f"Selected document: {uploaded_file.name}")

        if st.button("Process PDF", type="primary"):
            try:
                with st.spinner("Extracting document text..."):
                    uploaded_records = process_uploaded_pdf(
                        pdf_bytes=uploaded_file.getvalue(),
                        filename=uploaded_file.name,
                        language=upload_language,
                        mode=extraction_mode,
                    )

                st.session_state["uploaded_records"] = uploaded_records
                st.session_state["uploaded_filename"] = uploaded_file.name

                st.success(
                    f"Successfully processed {len(uploaded_records)} page(s)."
                )

            except Exception as error:
                st.error(f"Document processing failed: {error}")

    if "uploaded_records" in st.session_state:
        records = st.session_state["uploaded_records"]

        st.divider()
        st.subheader("Uploaded Document Results")

        st.metric("Pages Processed", len(records))

        results_df = pd.DataFrame([
            {
                "Page": record["page"],
                "Language": record["language"],
                "Extraction Method": record["method"],
                "Manual Review Required": record["review_required"],
            }
            for record in records
        ])

        st.dataframe(results_df, use_container_width=True)

        st.subheader("Extracted Text")

        for record in records:
            with st.expander(f"Page {record['page']}"):
                st.write(record["text"] or "No text extracted.")

                if record["review_required"]:
                    st.warning(
                        record.get("review_note") or "Manual review required."
                    )

        download_data = json.dumps(
            records,
            ensure_ascii=False,
            indent=2,
        )

        st.download_button(
            "Download Extraction Results (JSON)",
            data=download_data,
            file_name="uploaded_document_extraction.json",
            mime="application/json",
        )


    summary_path = ARTIFACTS_DIR / "task1" / "task1_summary.json"
    metrics_path = ARTIFACTS_DIR / "task1" / "ocr_metrics.json"
    duplicate_path = ARTIFACTS_DIR / "task1" / "duplicate_report.json"
    extraction_path = ARTIFACTS_DIR / "task1" / "document_extractions.jsonl"

    if summary_path.exists():
        st.subheader("Processing Summary")
        show_json_file(summary_path)

    if metrics_path.exists():
        st.subheader("OCR Evaluation")
        show_json_file(metrics_path)

    if duplicate_path.exists():
        st.subheader("Duplicate Detection")
        show_json_file(duplicate_path)

    if extraction_path.exists():
        records = load_jsonl(extraction_path)
        st.subheader("Extracted Document Records")
        st.metric("Extraction Records", len(records))

        if records:
            df = pd.DataFrame(records)
            st.dataframe(df, use_container_width=True)

            if "language" in df.columns:
                st.subheader("Language Distribution")
                st.bar_chart(df["language"].value_counts())

    st.divider()
    st.subheader("All Task 1 Artifacts")
    show_artifact_folder("task1")


# ---------------------------------------------------------
# TASK 2 – LEGAL RETRIEVAL
# ---------------------------------------------------------

elif page == "Task 2 – Legal Retrieval":

    task_heading(
        2,
        "Legal Information Retrieval",
        "Explore retrieval results and evaluation artifacts from the four retrieval approaches.",
    )

    st.subheader("Retrieval Methods")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**BM25 Retrieval**")
        st.write("Lexical retrieval using term-frequency statistics.")

        st.markdown("**Dense Retrieval**")
        st.write("Semantic retrieval using sentence embeddings.")

    with col2:
        st.markdown("**Hybrid Retrieval**")
        st.write("Combines lexical and semantic rankings using RRF.")

        st.markdown("**Knowledge Graph**")
        st.write("Represents legal document and citation relationships.")

    st.divider()

    st.subheader("Recorded Evaluation Results")

    results = pd.DataFrame(
        [
            ["BM25", 1.00, 0.95],
            ["Dense Retrieval", 0.95, 0.7783],
            ["Hybrid Retrieval", 0.95, 0.85],
            ["Knowledge Graph OFF", 0.95, 0.85],
            ["Knowledge Graph ON", 0.95, 0.7333],
        ],
        columns=["Method", "Recall@5", "MRR@5"],
    )

    st.dataframe(results, use_container_width=True)

    st.bar_chart(
        results.set_index("Method")[["Recall@5", "MRR@5"]]
    )

    st.caption(
        "These are the recorded experiment results. "
        "The current graph experiment is preliminary."
    )

    st.divider()
    st.subheader("Task 2 Generated Artifacts")
    show_artifact_folder("task2")



# --------------------------------------------------
# LEGAL SEARCH ASSISTANT
# --------------------------------------------------

elif page == "Legal Search Assistant":

    st.title("⚖️ Legal Search Assistant")
    st.write(
        "Search the legal corpus using BM25 retrieval "
        "and inspect relevant legal documents."
    )

    st.divider()

    query = st.text_input(
        "Enter your legal question",
        placeholder="Example: What are the requirements for a valid contract?"
    )

    top_k = st.slider(
        "Number of results",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Search Legal Documents", type="primary"):

        if not query.strip():
            st.warning("Please enter a legal question.")

        else:
            try:
                import importlib.util

                bm25_path = (
                    PROJECT_ROOT / "scripts" / "task2_bm25.py"
                )

                spec = importlib.util.spec_from_file_location(
                    "task2_bm25", bm25_path
                )
                bm25_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(bm25_module)

                documents = bm25_module.load_jsonl(
                    bm25_module.DOCUMENTS_FILE
                )

                chunks = []
                for document in documents:
                    chunks.extend(
                        bm25_module.create_chunks(document)
                    )

                tokenized_chunks = [
                    bm25_module.tokenize(chunk["text"])
                    for chunk in chunks
                ]

                bm25 = bm25_module.BM25(tokenized_chunks)

                query_data = {"question": query}

                results = bm25_module.retrieve(
                    query_data,
                    chunks,
                    bm25,
                    tokenized_chunks,
                    top_k=top_k
                )

                st.success(f"Found {len(results)} results.")

                for result in results:

                    with st.expander(
                        f"Rank {result['rank']} | "
                        f"{result['title']} | "
                        f"Score: {result['score']}"
                    ):

                        st.write(
                            f"**Document ID:** "
                            f"{result['document_id']}"
                        )

                        st.write(
                            f"**Court:** {result['court']}"
                        )

                        st.write(
                            f"**Decision Date:** "
                            f"{result['decision_date']}"
                        )

                        st.write(
                            f"**Document Type:** "
                            f"{result['document_type']}"
                        )

                        st.write("**Retrieved Legal Text:**")
                        st.write(result["text"])

                        st.write("**Citations:**")
                        st.write(result["citations"])

            except Exception as error:
                st.error(f"Search failed: {error}")


# ---------------------------------------------------------
# TASK 3 – RERANKING
# ---------------------------------------------------------

elif page == "Task 3 – Reranking":

    task_heading(
        3,
        "Learning-to-Rank and Reranking",
        "Compare reranking configurations and inspect evaluation reports.",
    )

    st.subheader("Model Configurations")

    st.markdown("""
    **Configuration A**
    - Query embedding
    - Passage embedding
    - Absolute embedding difference
    - Element-wise embedding product

    **Configuration B**
    - Query embedding
    - Passage embedding
    """)

    validation = pd.DataFrame(
        {
            "Configuration": ["A", "B"],
            "Validation MRR@5": [0.6111, 0.5278],
        }
    )

    public = pd.DataFrame(
        {
            "Method": [
                "Hybrid Baseline",
                "Configuration A",
                "Configuration B",
            ],
            "Recall@5": [1.00, 1.00, 1.00],
            "MRR@5": [0.85, 0.6283, 0.59],
        }
    )

    st.subheader("Validation Results")
    st.dataframe(validation, use_container_width=True)
    st.bar_chart(validation.set_index("Configuration"))

    st.subheader("Public Evaluation")
    st.dataframe(public, use_container_width=True)
    st.bar_chart(public.set_index("Method")[["MRR@5"]])

    st.caption(
        "Configuration A performed better than B on validation. "
        "The hybrid baseline achieved the highest public MRR@5."
    )

    st.divider()
    st.subheader("Task 3 Generated Artifacts")
    show_artifact_folder("task3")


# ---------------------------------------------------------
# TASK 4 – MEETING INTELLIGENCE
# ---------------------------------------------------------

elif page == "Task 4 – Meeting Intelligence":

    task_heading(
        4,
        "Meeting Intelligence",
        "Inspect classification performance and generated structured meeting minutes.",
    )

    report_path = ARTIFACTS_DIR / "task4" / "task4_classifier_report.json"
    minutes_json = ARTIFACTS_DIR / "task4" / "client_a_structured_minutes.json"
    minutes_md = ARTIFACTS_DIR / "task4" / "client_a_structured_minutes.md"

    st.subheader("Classification Performance")

    metrics = pd.DataFrame(
        [
            ["Frozen Encoder Baseline", 0.1886, 0.2257],
            ["Contextual Fine-Tuned Model", 0.7999, 0.8031],
        ],
        columns=["Model", "Dev Macro-F1", "Public Macro-F1"],
    )

    st.dataframe(metrics, use_container_width=True)
    st.bar_chart(metrics.set_index("Model"))

    if report_path.exists():
        with st.expander("Detailed classifier report"):
            show_json_file(report_path)

    st.divider()
    st.subheader("Generated Meeting Minutes")

    if minutes_md.exists():
        st.markdown(minutes_md.read_text(encoding="utf-8"))

    elif minutes_json.exists():
        show_json_file(minutes_json)

    else:
        st.info("Meeting minutes have not been generated yet.")

    st.caption(
        "Generated minutes are draft outputs and require human review."
    )

    st.divider()
    st.subheader("All Task 4 Artifacts")
    show_artifact_folder("task4")


# ---------------------------------------------------------
# TASK 5 – SYSTEM TESTING
# ---------------------------------------------------------

elif page == "Task 5 – System Testing":

    task_heading(
        5,
        "System Testing and Reliability",
        "Review client isolation, document authorization, failure handling and performance measurements.",
    )

    report_path = ARTIFACTS_DIR / "task5" / "task5_system_report.json"

    if report_path.exists():
        report = load_json(report_path)

        st.subheader("System Test Report")
        st.json(report)

    else:
        st.warning("Task 5 system report not found.")

    st.divider()

    st.subheader("Test Coverage")

    tests = [
        "Client isolation",
        "Document-level authorization",
        "Version comparison",
        "Unknown-client handling",
        "Missing-version handling",
        "Missing-file failure simulation",
        "Lookup performance benchmark",
        "Memory measurement",
    ]

    for test in tests:
        st.write(f"✓ {test}")

    st.caption(
        "These are local functional tests, not production-grade security certification."
    )

    st.divider()
    st.subheader("Task 5 Artifacts")
    show_artifact_folder("task5")


# ---------------------------------------------------------
# GENERAL ARTIFACT EXPLORER
# ---------------------------------------------------------

elif page == "Artifact Explorer":

    st.title("Artifact Explorer")
    st.write("Browse generated files from all five project tasks.")
    st.divider()

    if not ARTIFACTS_DIR.exists():
        st.warning("Artifacts directory not found.")

    else:
        all_files = find_files(ARTIFACTS_DIR)

        if not all_files:
            st.info("No artifacts available.")

        else:
            selected = st.selectbox(
                "Choose a file",
                all_files,
                format_func=lambda path: str(path.relative_to(PROJECT_ROOT)),
            )

            st.caption(f"Selected file: {selected.name}")

            if selected.suffix.lower() == ".json":
                show_json_file(selected)

            elif selected.suffix.lower() == ".jsonl":
                records = load_jsonl(selected)
                st.dataframe(pd.DataFrame(records), use_container_width=True)

            elif selected.suffix.lower() == ".csv":
                st.dataframe(
                    pd.read_csv(selected),
                    use_container_width=True,
                )

            elif selected.suffix.lower() == ".md":
                st.markdown(selected.read_text(encoding="utf-8"))

            elif selected.suffix.lower() == ".txt":
                st.text(selected.read_text(encoding="utf-8"))

            else:
                st.info("Preview is not available for this file type.")


# ---------------------------------------------------------
# ABOUT PAGE
# ---------------------------------------------------------

elif page == "About VAIDH":

    st.title("About VAIDH")

    st.subheader("Legal AI Assistant")

    st.write("""
    VAIDH is an applied AI system developed for the Exploration Lab,
    IIT Kanpur assignment.

    Its objective is to support legal document processing,
    information retrieval, reranking, meeting intelligence
    and system-level validation through an integrated interface.
    """)

    st.divider()

    st.subheader("Technology Stack")

    st.markdown("""
    - Python
    - Streamlit
    - PyTorch
    - Hugging Face
    - Sentence Transformers
    - FAISS
    - Scikit-learn
    - BM25
    - NetworkX
    - Tesseract OCR
    - PyMuPDF
    - Pandas and NumPy
    """)

    st.divider()

    st.write("**Project:** VAIDH – Applied AI Developer Assignment")
    st.write("**Organization:** Exploration Lab, IIT Kanpur")
