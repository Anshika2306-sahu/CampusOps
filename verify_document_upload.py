import io
from pathlib import Path
from fastapi import UploadFile, HTTPException

try:
    from main import upload_document_endpoint
    from services.rag.vector_store import vector_store
    from services.rag.document_parser import extract_text_from_file
    from models.identity import AccessLevel
except ImportError:
    from campusops.main import upload_document_endpoint
    from campusops.services.rag.vector_store import vector_store
    from campusops.services.rag.document_parser import extract_text_from_file
    from campusops.models.identity import AccessLevel


def create_sample_docx(path: Path, text: str) -> None:
    import docx
    doc = docx.Document()
    doc.add_heading("University Official Notice", level=1)
    doc.add_paragraph(text)
    doc.save(str(path))


def run_upload_verification():
    print("============================================================", flush=True)
    print("   ADMIN DOCUMENT UPLOAD & PARSER VERIFICATION", flush=True)
    print("============================================================", flush=True)

    temp_dir = Path("data") / "test_docs"
    temp_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------
    # TEST 1: Document Parser Verification (.txt & .docx)
    # ----------------------------------------------------
    print("\n1. Testing Document Parsers (.txt and .docx)...", flush=True)
    sample_text = (
        "Under Circular #LIB-99, the Central Library remains open until 2:00 AM during examination weeks. "
        "Late return of reference books incurs a penalty fine of 50 INR per day."
    )
    txt_path = temp_dir / "library_notice.txt"
    txt_path.write_text(sample_text, encoding="utf-8")
    parsed_txt = extract_text_from_file(txt_path)
    assert "2:00 AM" in parsed_txt and "50 INR" in parsed_txt
    print("   PASS: .txt file parser extracted content accurately.", flush=True)

    docx_path = temp_dir / "library_notice.docx"
    create_sample_docx(docx_path, sample_text)
    parsed_docx = extract_text_from_file(docx_path)
    assert "2:00 AM" in parsed_docx and "50 INR" in parsed_docx
    print("   PASS: .docx file parser extracted content accurately.", flush=True)

    # ----------------------------------------------------
    # TEST 2: RBAC Security Check (Student Upload Rejected)
    # ----------------------------------------------------
    print("\n2. Testing RBAC: Student (Level 3) tries to upload...", flush=True)
    student_user = {"user_id": "22BCS042", "level": AccessLevel.LEVEL_3_USER.value}
    dummy_file = UploadFile(
        filename="fake_policy.txt",
        file=io.BytesIO(b"Fake student document"),
    )

    try:
        upload_document_endpoint(
            file=dummy_file,
            title="Fake Policy",
            category="GENERAL",
            required_access_level=3,
            current_user=student_user,
        )
        assert False, "Security failure: Student was allowed to upload document!"
    except HTTPException as exc:
        assert exc.status_code == 403
        print(f"   PASS: Student upload rejected with 403 Forbidden ({exc.detail}).", flush=True)

    # ----------------------------------------------------
    # TEST 3: Admin Upload (HOD Level 1) & Vector DB Indexing
    # ----------------------------------------------------
    print("\n3. Testing Admin Upload: HOD (Level 1) uploads Library Notice...", flush=True)
    hod_user = {"user_id": "HOD_CS_01", "level": AccessLevel.LEVEL_1_EXEC.value}
    valid_file = UploadFile(
        filename="library_notice.txt",
        file=io.BytesIO(sample_text.encode("utf-8")),
    )

    upload_res = upload_document_endpoint(
        file=valid_file,
        title="Central Library Extended Hours and Fine Rules",
        category="CAMPUS_SERVICES",
        required_access_level=3,
        current_user=hod_user,
    )
    assert upload_res["status"] == "success"
    assert upload_res["chunks_indexed"] >= 1
    doc_id = upload_res["doc_id"]
    print(f"   PASS: Document indexed -> doc_id='{doc_id}', chunks={upload_res['chunks_indexed']}.", flush=True)

    # ----------------------------------------------------
    # TEST 4: Querying the newly uploaded document in Vector DB
    # ----------------------------------------------------
    print("\n4. Testing Vector Search for newly uploaded document...", flush=True)
    search_hits = vector_store.hybrid_search(
        query="what is the library fine for late return and closing time?",
        user_level=3,
        top_k=2,
    )
    assert search_hits, "No search hits returned!"
    assert any("Central Library" in h["title"] for h in search_hits), (
        f"Uploaded document not found in top hits: {[h['title'] for h in search_hits]}"
    )
    print(f"   PASS: Hybrid Search matched uploaded notice: '{search_hits[0]['title']}'.", flush=True)

    # ----------------------------------------------------
    # TEST 5: Auto-Update / Replacement without duplicate chunks
    # ----------------------------------------------------
    print("\n5. Testing Live Document Update (Modifying fine from 50 INR to 100 INR)...", flush=True)
    updated_text = (
        "Under REVISED Circular #LIB-99-B, the Central Library remains open until 2:00 AM during examination weeks. "
        "Late return of reference books incurs an updated penalty fine of 100 INR per day."
    )
    update_file = UploadFile(
        filename="library_notice_v2.txt",
        file=io.BytesIO(updated_text.encode("utf-8")),
    )

    update_res = upload_document_endpoint(
        file=update_file,
        title="Central Library Extended Hours and Fine Rules", # Same title -> same doc_id
        category="CAMPUS_SERVICES",
        required_access_level=3,
        current_user=hod_user,
    )
    assert update_res["status"] == "success"
    assert update_res["old_chunks_replaced"] >= 1, "Old chunks were not replaced!"
    print(f"   PASS: Live update successful: replaced {update_res['old_chunks_replaced']} old chunks with new version.", flush=True)

    # Search again to verify new 100 INR fine is returned
    search_updated = vector_store.hybrid_search(
        query="what is the updated fine for late library books?",
        user_level=3,
        top_k=1,
    )
    assert "100 INR" in search_updated[0]["text"], (
        f"Expected updated 100 INR in text, got: {search_updated[0]['text']}"
    )
    print(f"   PASS: Vector DB returns updated policy content: '100 INR' per day.", flush=True)

    print("\n============================================================", flush=True)
    print(">>> ALL ADMIN UPLOAD & LIVE AUTO-UPDATE TESTS PASSED! <<<", flush=True)
    print("============================================================", flush=True)


if __name__ == "__main__":
    run_upload_verification()
