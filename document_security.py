import io
import os
import re
import json
import shutil
import hashlib
from datetime import datetime, timezone
from pypdf import PdfReader

MAX_PDF_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB hard cap
VALID_ROLES = {"analyst", "manager", "executive", "admin"}


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF fails size, filename, header, or parse checks."""


class DuplicatePolicyError(ValueError):
    """Raised when an uploaded PDF has identical SHA-256 content to the active version."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_pdf_filename(filename: str) -> str:
    base = os.path.basename((filename or "").strip())
    if not base or not base.lower().endswith(".pdf"):
        raise PDFValidationError("Only .pdf files are permitted.")
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", base[:-4]).strip("._")
    if not stem:
        raise PDFValidationError("Invalid PDF filename.")
    return f"{stem}.pdf"


def validate_pdf_bytes(filename: str, raw_bytes: bytes) -> dict:
    """RAG #2: Validate filename, size limit, %PDF- magic bytes, and pypdf readability BEFORE writing to disk."""
    safe_name = sanitize_pdf_filename(filename)

    if not raw_bytes:
        raise PDFValidationError("Uploaded PDF is empty (0 bytes).")
    if len(raw_bytes) > MAX_PDF_SIZE_BYTES:
        mb = len(raw_bytes) / (1024 * 1024)
        raise PDFValidationError(f"PDF size ({mb:.2f} MB) exceeds the 10 MB limit.")
    if not raw_bytes.startswith(b"%PDF-"):
        raise PDFValidationError("Invalid file signature: missing %PDF- header.")

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        if reader.is_encrypted:
            raise PDFValidationError("Password-protected/encrypted PDFs are not allowed.")
        num_pages = len(reader.pages)
        if num_pages == 0:
            raise PDFValidationError("PDF contains 0 pages.")
        extracted_chars = sum(len((page.extract_text() or "").strip()) for page in reader.pages)
        if extracted_chars < 10:
            raise PDFValidationError("PDF contains no readable text (blank or un-OCRed scan).")
    except PDFValidationError:
        raise
    except Exception as exc:
        raise PDFValidationError(f"Corrupted or unreadable PDF: {exc}") from exc

    return {
        "safe_filename": safe_name,
        "size_bytes": len(raw_bytes),
        "page_count": num_pages,
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }


def load_doc_metadata(metadata_path: str = os.path.join("data", "doc_metadata.json")) -> dict:
    if not os.path.exists(metadata_path):
        return {}
    with open(metadata_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def save_doc_metadata(metadata: dict, metadata_path: str = os.path.join("data", "doc_metadata.json")) -> None:
    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    tmp_path = f"{metadata_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, metadata_path)


def resolve_allowed_roles(filename: str, metadata: dict) -> list[str]:
    """
    RAG #4 (Fail-Closed RBAC):
    Any document missing from metadata or lacking explicit allowed_roles returns [] (hidden from EVERYONE).
    """
    entry = metadata.get(filename)
    if entry is None:
        return []

    if isinstance(entry, list):
        return sorted({str(r).lower().strip() for r in entry if str(r).lower().strip() in VALID_ROLES})

    if isinstance(entry, dict) and isinstance(entry.get("allowed_roles"), list):
        return sorted({str(r).lower().strip() for r in entry["allowed_roles"] if str(r).lower().strip() in VALID_ROLES})

    return []


def save_versioned_pdf(
    filename: str,
    raw_bytes: bytes,
    access_level: str,
    department: str,
    uploaded_by: str,
    allowed_roles: list[str] | None = None,
    data_dir: str = "data",
    metadata_path: str = os.path.join("data", "doc_metadata.json"),
) -> dict:
    """
    RAG #2 + #3:
    1. Validate PDF in memory before touching disk.
    2. Never overwrite an existing policy: archive old version in data/archive/ and bump version number.
    3. Persist explicit RBAC roles & version history in doc_metadata.json.
    """
    if allowed_roles is None:
        if access_level == "executive":
            allowed_roles = ["executive", "admin"]
        elif access_level == "manager":
            allowed_roles = ["manager", "executive", "admin"]
        else:
            allowed_roles = ["analyst", "manager", "executive", "admin"]

    clean_roles = sorted({r.lower().strip() for r in allowed_roles if r.lower().strip() in VALID_ROLES})
    if not clean_roles:
        raise PDFValidationError("At least one valid allowed role must be specified.")
    if "admin" not in clean_roles:
        clean_roles.append("admin")

    info = validate_pdf_bytes(filename, raw_bytes)
    safe_name = info["safe_filename"]
    sha256 = info["sha256"]

    os.makedirs(data_dir, exist_ok=True)
    archive_dir = os.path.join(data_dir, "archive")
    target_path = os.path.join(data_dir, safe_name)

    metadata = load_doc_metadata(metadata_path)
    existing_entry = metadata.get(safe_name)
    history = []
    new_version = 1
    archived_rel_path = None

    if os.path.exists(target_path):
        with open(target_path, "rb") as existing_f:
            existing_sha = hashlib.sha256(existing_f.read()).hexdigest()
        if existing_sha == sha256:
            raise DuplicatePolicyError(f"Policy '{safe_name}' with identical content is already active.")

        old_version = 1
        if isinstance(existing_entry, dict):
            old_version = int(existing_entry.get("version", 1))
            history = list(existing_entry.get("history", []))

        os.makedirs(archive_dir, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        stem = safe_name[:-4]
        archived_filename = f"{stem}_v{old_version}_{stamp}.pdf"
        archived_abs_path = os.path.join(archive_dir, archived_filename)
        shutil.move(target_path, archived_abs_path)

        archived_rel_path = os.path.join("archive", archived_filename).replace("\\", "/")
        history.append({
            "version": old_version,
            "archived_file": archived_rel_path,
            "sha256": existing_sha,
            "archived_at": _now_iso(),
            "replaced_by": uploaded_by,
        })
        new_version = old_version + 1

    # Atomic write so partial/corrupted files never land in data/
    tmp_pdf = f"{target_path}.tmp"
    with open(tmp_pdf, "wb") as f:
        f.write(raw_bytes)
    os.replace(tmp_pdf, target_path)

    now_iso = _now_iso()
    metadata[safe_name] = {
        "access_level": access_level,
        "allowed_roles": clean_roles,
        "department": department.strip() or "Uploaded Policy",
        "version": new_version,
        "sha256": sha256,
        "page_count": info["page_count"],
        "size_bytes": info["size_bytes"],
        "uploaded_by": uploaded_by,
        "updated_at": now_iso,
        "history": history,
    }
    save_doc_metadata(metadata, metadata_path)

    return {
        "filename": safe_name,
        "version": new_version,
        "previous_archived_as": archived_rel_path,
        "access_level": access_level,
        "allowed_roles": clean_roles,
        "department": metadata[safe_name]["department"],
        "page_count": info["page_count"],
        "size_bytes": info["size_bytes"],
        "sha256": sha256,
        "updated_at": now_iso,
    }