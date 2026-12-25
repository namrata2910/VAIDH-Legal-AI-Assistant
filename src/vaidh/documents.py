from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import fitz
from PIL import Image
import pytesseract


@dataclass
class PageExtraction:
    document_id: str
    version_id: str
    path: str
    page: int
    language: str
    visibility: str
    method: str
    text: str
    native_text: str
    ocr_text: str | None
    sha256: str
    matter_id: str | None = None
    review_required: bool = False
    review_note: str | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ocr_page(page: fitz.Page, language: str, dpi: int = 300) -> str:
    if shutil.which("tesseract") is None:
        raise RuntimeError("Tesseract executable was not found. Install Tesseract and add it to PATH.")
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
    image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    try:
        return pytesseract.image_to_string(image, lang="eng" if language == "en" else "hin", config="--psm 6")
    except pytesseract.TesseractError as exc:
        raise RuntimeError(
            f"Tesseract failed for language '{language}'. Check `tesseract --list-langs` "
            f"and install the required traineddata. Original error: {exc}"
        ) from exc


def _looks_corrupt(text: str) -> bool:
    if not text.strip():
        return True
    replacement = text.count("\ufffd") / max(len(text), 1)
    controls = sum(ord(ch) < 32 and ch not in "\n\r\t" for ch in text) / max(len(text), 1)
    return replacement > 0.005 or controls > 0.01


def extract_page(
    pack_root: Path,
    rel_path: str,
    page_number: int,
    document_id: str,
    version_id: str,
    language: str,
    visibility: str,
    mode: str,
    matter_id: str | None = None,
) -> PageExtraction:
    path = (pack_root / rel_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    with fitz.open(path) as pdf:
        if page_number < 1 or page_number > len(pdf):
            raise ValueError(f"Requested page {page_number} is outside {rel_path} ({len(pdf)} pages).")
        page = pdf[page_number - 1]
        native = page.get_text("text") or ""
        ocr: str | None = None

        if mode == "ocr":
            ocr = _ocr_page(page, language)
            chosen, method = ocr, "tesseract_ocr"
            review = False
            note = None
        elif mode == "native_text_or_ocr":
            # The Hindi statute page is known to have visibly damaged native glyph extraction.
            # Preserve both versions so the reviewer can inspect the OCR against the PDF image.
            force_review_ocr = language == "hi" and rel_path.endswith("statute_contract_source_hi.pdf")
            if _looks_corrupt(native) or force_review_ocr:
                ocr = _ocr_page(page, language)
                chosen, method = (ocr, "tesseract_ocr_after_native_check") if ocr.strip() else (native, "native_text_review_required")
                review = True
                note = "Native extraction was empty/corrupted or visually suspect; compare native and OCR text with the PDF page before accepting."
            else:
                chosen, method, review, note = native, "native_pdf_text", False, None
        else:
            chosen, method, review, note = native, "native_pdf_text", False, None

    return PageExtraction(
        document_id=document_id,
        version_id=version_id,
        path=rel_path.replace("\\", "/"),
        page=page_number,
        language=language,
        visibility=visibility,
        method=method,
        text=chosen,
        native_text=native,
        ocr_text=ocr,
        sha256=sha256_file(path),
        matter_id=matter_id,
        review_required=review,
        review_note=note,
    )


_AMOUNT_RE = re.compile(
    r"(?i)(?:INR\s*)?(?:\u20b9\s*)?\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?\s*(?:rupees|रुपये)?"
)
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
    re.IGNORECASE,
)
_SECTION_RE = re.compile(r"\b(?:Section|Sec\.)\s+\d+[A-Za-z]?(?:\s+of\s+the\s+[A-Z][A-Za-z ]+Act(?:,\s*\d{4})?)?", re.IGNORECASE)
_ORG_RE = re.compile(
    r"\b[A-Z][A-Za-z&.'-]*(?:\s+[A-Z][A-Za-z&.'-]*){0,4}\s+(?:Components|Assemblies|Trading|Devices|Corporation|Limited|Ltd\.?|Pvt\.?\s+Ltd\.?)\b"
)


def extract_entities(text: str) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    patterns = [
        ("AMOUNT", _AMOUNT_RE),
        ("DATE", _DATE_RE),
        ("LEGAL_REFERENCE", _SECTION_RE),
        ("ORGANIZATION", _ORG_RE),
    ]
    seen: set[tuple[str, int, int]] = set()
    for label, pattern in patterns:
        for match in pattern.finditer(text):
            key = (label, match.start(), match.end())
            if key in seen:
                continue
            seen.add(key)
            entities.append({
                "label": label,
                "text": match.group(0),
                "start": match.start(),
                "end": match.end(),
            })
    return sorted(entities, key=lambda item: (item["start"], item["end"], item["label"]))


def normalise_for_cer(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def levenshtein_distance(a: str, b: str) -> int:
    # Memory-efficient character-level edit distance.
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


def character_error_rate(prediction: str, reference: str) -> float:
    pred = normalise_for_cer(prediction)
    ref = normalise_for_cer(reference)
    if not ref:
        return 0.0 if not pred else 1.0
    return levenshtein_distance(pred, ref) / len(ref)


def run_task1(pack_root: Path, output_dir: Path) -> dict[str, Any]:
    pack_root = pack_root.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    required = json.loads((pack_root / "data/required_inputs.json").read_text(encoding="utf-8"))
    manifest = json.loads((pack_root / "data/document_manifest.json").read_text(encoding="utf-8"))
    manifest_by_path = {row["path"]: row for row in manifest.get("public_raw_documents", [])}
    manifest_by_path.update({row["path"]: row for row in manifest.get("private_matter_documents", [])})

    tasks: list[tuple[str, int, str, str, str, str, str | None, str]] = []
    for sample in required["pdf_processing_samples"]:
        row = manifest_by_path.get(sample["path"], {})
        tasks.append((
            sample["path"], sample["pages"][0], row.get("document_id", Path(sample["path"]).stem),
            row.get("version_id", "v1"), sample["language"], "shared" if not row.get("matter_id") else "private",
            row.get("matter_id"), sample["mode"],
        ))

    
    for matter_id, paths in required["client_files"].items():

        # Skip metadata and instruction fields such as "use".
        if not isinstance(paths, (list, tuple)):
            continue

        for rel_path in paths:
            row = manifest_by_path.get(rel_path, {})

            tasks.append((
                rel_path,
                1,
                row.get("document_id", Path(rel_path).stem),
                row.get("version_id", "v1"),
                row.get("language", "en"),
                "private",
                matter_id,
                "native_only",
            ))


    extractions: list[PageExtraction] = []
    failures: list[dict[str, str]] = []
    for rel_path, page, doc_id, version_id, language, visibility, matter_id, mode in tasks:
        try:
            result = extract_page(pack_root, rel_path, page, doc_id, version_id, language, visibility, mode, matter_id)
            extractions.append(result)
            print(f"OK  {rel_path} [page {page}] -> {result.method}; {len(result.text)} chars")
        except Exception as exc:
            failures.append({"path": rel_path, "error": str(exc)})
            print(f"ERR {rel_path}: {exc}")

    extraction_path = output_dir / "document_extractions.jsonl"
    with extraction_path.open("w", encoding="utf-8") as handle:
        for item in extractions:
            row = asdict(item)
            row["entities"] = extract_entities(item.text)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Evaluate only the two synthetic scans against their supplied reference text.
    references_path = pack_root / "data/references/ocr_ground_truth.jsonl"
    references = [json.loads(line) for line in references_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_key = {(item.document_id, item.page): item for item in extractions}
    metrics = []
    for reference in references:
        item = by_key.get((reference["document_id"], reference["page"]))
        if item is None:
            metrics.append({"document_id": reference["document_id"], "status": "not_processed"})
            continue
        cer = character_error_rate(item.text, reference["reference_text"])
        metrics.append({
            "document_id": reference["document_id"],
            "page": reference["page"],
            "language": reference["language"],
            "sample": "synthetic controlled scan",
            "reference_characters_after_whitespace_normalisation": len(normalise_for_cer(reference["reference_text"])),
            "predicted_characters_after_whitespace_normalisation": len(normalise_for_cer(item.text)),
            "cer_whitespace_normalised": cer,
            "method": item.method,
        })
    metrics_path = output_dir / "ocr_metrics.json"
    metrics_path.write_text(json.dumps({"normalisation": "collapse all whitespace runs to one space and trim ends", "results": metrics}, ensure_ascii=False, indent=2), encoding="utf-8")

    duplicate = required["duplicate_check"]
    original = pack_root / duplicate["original"]
    alias = pack_root / duplicate["alias"]
    duplicate_report = {
        "original": duplicate["original"],
        "alias": duplicate["alias"],
        "original_sha256": sha256_file(original),
        "alias_sha256": sha256_file(alias),
        "byte_identical": sha256_file(original) == sha256_file(alias),
        "decision": "same_content_duplicate" if sha256_file(original) == sha256_file(alias) else "different_content",
    }
    (output_dir / "duplicate_report.json").write_text(json.dumps(duplicate_report, indent=2), encoding="utf-8")

    summary = {
        "requested_pages": len(tasks),
        "processed_pages": len(extractions),
        "failures": failures,
        "review_required": [item.path for item in extractions if item.review_required],
        "extractions_file": str(extraction_path),
        "ocr_metrics_file": str(metrics_path),
        "duplicate_report_file": str(output_dir / "duplicate_report.json"),
    }
    (output_dir / "task1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nProcessed {len(extractions)}/{len(tasks)} requested pages.")
    print(f"Review required: {summary['review_required']}")
    print(f"Outputs: {output_dir}")
    if failures:
        raise RuntimeError(f"Task 1 extraction had {len(failures)} failure(s); see task1_summary.json")
    return summary



def process_uploaded_pdf(
    pdf_bytes: bytes,
    filename: str,
    language: str = "en",
    mode: str = "auto",
) -> list[dict]:
    """
    Process an uploaded PDF using the existing VAIDH extract_page function.
    Returns one extraction record per page.
    """

    import tempfile

    if not filename.lower().endswith(".pdf"):
        raise ValueError("Please upload a PDF file.")

    if language not in {"en", "hi"}:
        raise ValueError("Language must be 'en' or 'hi'.")

    if mode not in {"auto", "ocr"}:
        raise ValueError("Mode must be 'auto' or 'ocr'.")

    records = []

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        pdf_path = temp_root / filename
        pdf_path.write_bytes(pdf_bytes)

        with fitz.open(pdf_path) as pdf:
            page_count = len(pdf)

        for page_number in range(1, page_count + 1):
            result = extract_page(
                pack_root=temp_root,
                rel_path=filename,
                page_number=page_number,
                document_id=Path(filename).stem,
                version_id="uploaded",
                language=language,
                visibility="private",
                mode=mode,
                matter_id=None,
            )

            records.append({
                "document_id": result.document_id,
                "version_id": result.version_id,
                "page": result.page,
                "language": result.language,
                "visibility": result.visibility,
                "method": result.method,
                "text": result.text,
                "sha256": result.sha256,
                "review_required": result.review_required,
                "review_note": result.review_note,
            })

    return records
