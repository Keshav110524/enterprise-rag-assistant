import os
import json
import shutil
from fastapi.testclient import TestClient

from document_security import MAX_PDF_SIZE_BYTES
from ingest import run_ingestion, ensure_index_exists, DATA_DIR, VECTORSTORE_DIR
from api import app


def make_valid_pdf_bytes(text: str) -> bytes:
    """Generate a minimal, spec-compliant PDF in pure Python (no extra libs)."""
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
    return bytes(out)


meta_path = os.path.join(DATA_DIR, "doc_metadata.json")
with open(meta_path, "r", encoding="utf-8") as f:
    original_metadata = f.read()

test_policy = "_sprint1b_version_test.pdf"
unconfigured_pdf = "_sprint1b_unconfigured_secret.pdf"
archived_files_to_clean = []

print("\n================ SPRINT 1B VERIFICATION (RAG LOGIN + #1 TO #5) ================\n")

try:
    with TestClient(app) as client:
        # 1. JWT Login & Auth Gate
        assert client.get("/api/v1/documents").status_code == 401
        print("[PASS] JWT Auth: Unauthenticated /api/v1/documents blocked -> HTTP 401")

        analyst_tok = client.post("/api/v1/auth/login", json={"username": "analyst", "password": "Analyst@123"}).json()["access_token"]
        admin_tok = client.post("/api/v1/auth/login", json={"username": "admin", "password": "Admin@123"}).json()["access_token"]
        analyst_hdr = {"Authorization": f"Bearer {analyst_tok}"}
        admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
        print("[PASS] JWT Login: Analyst & Admin tokens issued cleanly")

        # 2. RAG #1: Admin-only cache clear & upload
        assert client.delete("/api/v1/cache", headers=analyst_hdr).status_code == 403
        assert client.delete("/api/v1/cache", headers=admin_hdr).status_code == 200
        pdf_v1 = make_valid_pdf_bytes("Sprint 1B Compliance Policy Version 1: Mandatory quarterly audit sign-off.")
        up_analyst = client.post(
            "/api/v1/ingest",
            headers=analyst_hdr,
            files={"file": (test_policy, pdf_v1, "application/pdf")},
            data={"access_level": "employee", "department": "QA"},
        )
        assert up_analyst.status_code == 403
        print("[PASS] RAG #1: Non-admin blocked (403) on /ingest & /cache; Admin allowed (200)")

        # 3. RAG #2: Validate PDF before saving (fake header + oversized >10MB)
        fake_pdf = client.post(
            "/api/v1/ingest",
            headers=admin_hdr,
            files={"file": ("evil.pdf", b"NOT_A_REAL_PDF_SCRIPT", "application/pdf")},
            data={"access_level": "employee", "department": "QA"},
        )
        assert fake_pdf.status_code == 400
        assert not os.path.exists(os.path.join(DATA_DIR, "evil.pdf"))

        huge_pdf = client.post(
            "/api/v1/ingest",
            headers=admin_hdr,
            files={"file": ("huge.pdf", b"%PDF-1.4\n" + b"A" * (MAX_PDF_SIZE_BYTES + 100), "application/pdf")},
            data={"access_level": "employee", "department": "QA"},
        )
        assert huge_pdf.status_code == 413
        assert not os.path.exists(os.path.join(DATA_DIR, "huge.pdf"))
        print("[PASS] RAG #2: Fake PDF (400) & >10MB PDF (413) rejected BEFORE touching disk")

        # 4. RAG #3: Policy Versioning (v1 -> duplicate 409 -> v2 archives v1)
        r_v1 = client.post(
            "/api/v1/ingest",
            headers=admin_hdr,
            files={"file": (test_policy, pdf_v1, "application/pdf")},
            data={"access_level": "employee", "department": "QA"},
        )
        assert r_v1.status_code == 200 and r_v1.json()["version"] == 1

        r_dup = client.post(
            "/api/v1/ingest",
            headers=admin_hdr,
            files={"file": (test_policy, pdf_v1, "application/pdf")},
            data={"access_level": "employee", "department": "QA"},
        )
        assert r_dup.status_code == 409

        pdf_v2 = make_valid_pdf_bytes("Sprint 1B Compliance Policy Version 2: Updated SLA to 24 hours.")
        r_v2 = client.post(
            "/api/v1/ingest",
            headers=admin_hdr,
            files={"file": (test_policy, pdf_v2, "application/pdf")},
            data={"access_level": "employee", "department": "QA"},
        )
        assert r_v2.status_code == 200
        v2_data = r_v2.json()
        assert v2_data["version"] == 2 and v2_data["previous_archived_as"]
        archived_abs = os.path.join(DATA_DIR, v2_data["previous_archived_as"])
        assert os.path.exists(archived_abs)
        archived_files_to_clean.append(archived_abs)
        print(f"[PASS] RAG #3: Policy versioned v1 -> v2 (duplicate blocked 409, v1 archived at {v2_data['previous_archived_as']})")

    # 5. RAG #4: Fail-Closed RBAC (PDF missing from doc_metadata.json is hidden from EVERYONE)
    unconf_path = os.path.join(DATA_DIR, unconfigured_pdf)
    with open(unconf_path, "wb") as f:
        f.write(make_valid_pdf_bytes("TOP SECRET UNCONFIGURED MERGER CODE ZETA-999."))
    stats = run_ingestion()
    assert unconfigured_pdf in stats["skipped_unconfigured"]
    with open(os.path.join(VECTORSTORE_DIR, "chunks.json"), "r", encoding="utf-8") as f:
        indexed_sources = {c["source"] for c in json.load(f)}
    assert unconfigured_pdf not in indexed_sources
    print(f"[PASS] RAG #4: Unconfigured PDF '{unconfigured_pdf}' skipped & hidden from ALL roles (Fail-Closed)")

    # 6. RAG #5: Auto-Index on Startup when vectorstore is missing
    shutil.rmtree(VECTORSTORE_DIR)
    assert not os.path.exists(os.path.join(VECTORSTORE_DIR, "faiss.index"))
    rebuilt = ensure_index_exists()
    assert rebuilt is True and os.path.exists(os.path.join(VECTORSTORE_DIR, "faiss.index"))
    print("[PASS] RAG #5: Missing vectorstore auto-rebuilt cleanly on startup")

    print("\nALL SPRINT 1B SECURITY & GOVERNANCE CHECKS PASSED!")
finally:
    for p in [os.path.join(DATA_DIR, test_policy), os.path.join(DATA_DIR, unconfigured_pdf), *archived_files_to_clean]:
        if os.path.exists(p):
            os.remove(p)
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(original_metadata)
    run_ingestion()