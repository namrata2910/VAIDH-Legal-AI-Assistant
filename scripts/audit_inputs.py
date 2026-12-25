from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
from collections import Counter


def load_jsonl(path: Path):
    with path.open('r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description='Read-only audit of the supplied IIT Kanpur assignment pack.')
    parser.add_argument('--pack', type=Path, default=Path('../Applied_AI_Student_Pack'))
    args = parser.parse_args()
    pack = args.pack.resolve()
    if not pack.is_dir():
        raise SystemExit(f'Pack directory not found: {pack}')

    required = json.loads((pack/'data/required_inputs.json').read_text(encoding='utf-8'))
    print(f'PACK: {pack}')
    errors=[]
    # All explicitly required files
    rels = [
        'README.md','DATA_FORMAT.md','Applied_AI_Assignment.pdf','data/required_inputs.json',
        'data/clean_corpus/documents.jsonl','data/clean_corpus/splits.jsonl',
        'data/evaluation/retrieval_queries.jsonl','data/evaluation/retrieval_reference_passages.jsonl',
        'data/meetings/train.jsonl','data/meetings/dev.jsonl','data/meetings/public_eval.jsonl',
        'data/meetings/client_a_meeting.txt','data/meetings/label_schema.json',
        'data/references/claim_checks.jsonl','data/references/ocr_ground_truth.jsonl',
        'data/references/review_example.json','data/document_manifest.json','data/scenario_checks.json',
    ]
    for rel in rels:
        ok=(pack/rel).is_file()
        print(('OK   ' if ok else 'MISS ')+rel)
        if not ok: errors.append(rel)

    docs=load_jsonl(pack/'data/clean_corpus/documents.jsonl')
    word_count=sum(len(d['text'].split()) for d in docs)
    print(f'CORPUS: records={len(docs)}, unique_ids={len({d["document_id"] for d in docs})}, words={word_count:,}')
    if len(docs)!=244 or word_count!=1_000_000: errors.append('corpus count mismatch')

    splits=load_jsonl(pack/'data/clean_corpus/splits.jsonl')
    print('CORPUS SPLITS:', dict(Counter(x['split'] for x in splits)))
    for name, expected in [('train',80),('dev',10),('public_eval',10)]:
        rows=load_jsonl(pack/f'data/meetings/{name}.jsonl')
        print(f'MEETINGS {name}: {len(rows)} meetings, {sum(len(r["spans"]) for r in rows)} labelled spans')
        if len(rows)!=expected: errors.append(f'meeting split {name} count mismatch')

    # Intentional duplicate check
    a=pack/'data/raw_pdfs/statute_contract_source_hi.pdf'
    b=pack/'data/raw_pdfs/statute_contract_source_hi_duplicate.pdf'
    ha,hb=sha256(a),sha256(b)
    print(f'HINDI DUPLICATE: identical={ha==hb}, sha256={ha}')
    if ha!=hb: errors.append('Hindi duplicate does not match')

    try:
        import fitz
        pdfs=[
            ('data/raw_pdfs/statute-contract_source_en.pdf',31),
            ('data/raw_pdfs/statute_contract_source_hi.pdf',2),
            ('data/raw_pdfs/controlled_ocr_en_scan.pdf',1),
            ('data/raw_pdfs/controlled_ocr_hi_scan.pdf',1),
            ('data/matters/matter-a/petition.pdf',1),
            ('data/matters/matter-a/response_v1.pdf',1),
            ('data/matters/matter-a/response_v2.pdf',1),
            ('data/matters/matter-b/private_note.pdf',1),
            ('data/matters/matter-b/response.pdf',1),
        ]
        for rel,page in pdfs:
            doc=fitz.open(pack/rel)
            valid=page<=len(doc)
            chars=len(doc[page-1].get_text()) if valid else 0
            print(f'PDF: {rel}: pages={len(doc)}, requested_page={page}, native_chars={chars}')
            if not valid: errors.append(f'PDF page missing: {rel}:{page}')
    except ImportError:
        print('PDF CHECK: PyMuPDF not installed; install requirements and rerun.')

    if errors:
        print('\nAUDIT RESULT: FAIL')
        for e in errors: print(' -',e)
        return 1
    print('\nAUDIT RESULT: PASS (source files were not modified)')
    return 0

if __name__=='__main__':
    sys.exit(main())
