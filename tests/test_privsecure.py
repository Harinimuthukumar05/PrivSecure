import io
import hashlib

import cv2
import fitz
import numpy as np

import data_redaction_testing as dr
import storage_backend as storage
import app as app_module
from app import app


def test_aadhaar_validation_accepts_synthetic_verhoeff_value():
    prefix = "73625758217"
    candidate = next(
        prefix + str(last_digit)
        for last_digit in range(10)
        if dr.validateVerhoeff(prefix + str(last_digit))
    )
    assert dr.validateVerhoeff(candidate) is True


def test_aadhaar_validation_rejects_invalid_value():
    assert dr.validateVerhoeff("123456789012") is False


def test_pan_regex_and_alphanumeric_masking():
    pan = "ABCDE1234F"
    assert dr.PAN_RE.fullmatch(pan)
    masked = dr._partial_mask(pan, keep_last=3)
    assert masked == "XXXXXXX34F"


def test_phone_variants_are_detected():
    assert dr.PHONE_RE.search("+91 9876543210")
    assert dr.PHONE_RE.search("98765-43210")


def test_false_positive_phone_guard():
    assert dr.PHONE_RE.search("9876543210")
    assert not dr.PHONE_RE.search("1234567890")


def test_email_detection():
    assert dr.EMAIL_RE.search("person@example.test")
    assert not dr.EMAIL_RE.search("example")


def test_pdf_redaction_removes_text(tmp_path):
    source = tmp_path / "source.pdf"
    output = tmp_path / "redacted.pdf"
    doc = fitz.open()
    page = doc.new_page(width=300, height=300)
    page.insert_text((50, 100), "ABCDE1234F")
    page.insert_text((50, 140), "9876543210")
    doc.save(source)
    doc.close()

    result = dr.create_redacted_document(
        str(source), str(output),
        {"pan_number": "ABCDE1234F", "phone_number": "9876543210"},
    )

    assert result["success"] is True
    check = fitz.open(output)
    text = " ".join(page.get_text() for page in check)
    check.close()
    assert "ABCDE1234F" not in text
    assert "9876543210" not in text


def test_image_redaction_paints_sensitive_box(tmp_path):
    source = tmp_path / "source.png"
    output = tmp_path / "redacted.png"
    image = np.full((200, 400, 3), 255, dtype=np.uint8)
    cv2.putText(image, "ABCDE1234F", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.imwrite(str(source), image)

    result = dr.create_redacted_document(
        str(source), str(output),
        {"pan_number": "ABCDE1234F"},
        [{"text": "ABCDE1234F", "bbox": [[20, 75], [260, 75], [260, 105], [20, 105]], "confidence": 0.99}],
    )

    assert result["success"] is True
    redacted = cv2.imread(str(output))
    assert redacted is not None
    assert np.all(redacted[75:105, 20:260] == 0)


def test_status_endpoint_has_safe_payload():
    client = app.test_client()
    response = client.get("/api/status")
    assert response.status_code == 200
    payload = response.get_json()
    assert "firebase_enabled" in payload


def test_unsupported_upload_type():
    client = app.test_client()
    response = client.post("/api/extract", data={"file": (io.BytesIO(b"text"), "fake.txt")}, content_type="multipart/form-data")
    assert response.status_code == 415


def test_pdf_multi_page_redaction_preserves_source_and_removes_text(tmp_path):
    source = tmp_path / "multi.pdf"
    output = tmp_path / "multi-redacted.pdf"
    doc = fitz.open()
    for text in ("PAN ABCDE1234F", "PHONE 9876543210"):
        page = doc.new_page(width=400, height=300)
        page.insert_text((20, 80), text)
    doc.save(source)
    doc.close()

    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    result = dr.create_redacted_document(
        str(source), str(output),
        {"pan_number": "ABCDE1234F", "phone_number": "9876543210"},
    )

    assert result["success"] is True
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash
    check = fitz.open(output)
    extracted = "\n".join(page.get_text() for page in check)
    check.close()
    assert "ABCDE1234F" not in extracted
    assert "9876543210" not in extracted


def test_pdf_redaction_has_no_hidden_stream_text(tmp_path):
    source = tmp_path / "hidden.pdf"
    output = tmp_path / "hidden-redacted.pdf"
    doc = fitz.open()
    page = doc.new_page(width=300, height=300)
    page.insert_text((30, 100), "secret synthetic value 7362575821")
    doc.save(source)
    doc.close()

    dr.create_redacted_document(
        str(source), str(output),
        {"aadhaar_number": "7362575821"},
    )
    with fitz.open(output) as check:
        assert b"7362575821" not in check.tobytes()
        assert "7362575821" not in " ".join(page.get_text() for page in check)


def test_mocked_ocr_overlay_and_bounding_box(tmp_path, monkeypatch):
    payload = {
        "IsErroredOnProcessing": False,
        "ParsedResults": [{"TextOverlay": {"Lines": [{
            "LineText": "PAN ABCDE1234F",
            "Words": [{"Left": 10, "Top": 20, "Width": 140, "Height": 30}],
        }]}}],
    }
    monkeypatch.setattr(dr, "_ocr_space_upload", lambda image: payload)
    lines = dr.ocr_space_extract(np.zeros((100, 200, 3), dtype=np.uint8))
    assert lines
    assert lines[0]["text"] == "PAN ABCDE1234F"
    assert lines[0]["bbox"] == [[10, 20], [150, 20], [150, 50], [10, 50]]


def test_ocr_coordinates_scale_from_2x_variant():
    lines = [{"text": "ABCDE1234F", "bbox": [[20, 40], [220, 40], [220, 80], [20, 80]], "confidence": 0.99}]
    dr.scale_ocr_boxes_to_source(lines, source_width=200, source_height=100, variant_width=400, variant_height=200)
    assert lines[0]["bbox"] == [[10.0, 20.0], [110.0, 20.0], [110.0, 40.0], [10.0, 40.0]]


def test_synthetic_pdf_to_images_handles_multiple_pages(tmp_path):
    source = tmp_path / "pages.pdf"
    doc = fitz.open()
    doc.new_page(width=200, height=200).insert_text((20, 40), "Page 1 synthetic")
    doc.new_page(width=200, height=200).insert_text((20, 40), "Page 2 synthetic")
    doc.save(source)
    doc.close()
    pages = dr.pdf_to_images(str(source))
    assert len(pages) == 2
    assert all(page.shape[0] > 0 and page.shape[1] > 0 for page in pages)


def test_image_output_is_flattened_and_opaque(tmp_path):
    source = tmp_path / "flat-source.png"
    output = tmp_path / "flat-output.png"
    image = np.full((120, 220, 4), 255, dtype=np.uint8)
    image[:, :, 3] = 128
    cv2.imwrite(str(source), cv2.cvtColor(image, cv2.COLOR_BGRA2BGR))

    dr.create_redacted_document(
        str(source), str(output),
        {"phone_number": "9876543210"},
        [{"text": "9876543210", "bbox": [[10, 20], [100, 20], [100, 50], [10, 50]], "confidence": 0.99}],
    )

    redacted = cv2.imread(str(output), cv2.IMREAD_UNCHANGED)
    assert redacted is not None
    assert redacted.shape[2] == 3
    assert np.all(redacted[20:50, 10:100] == 0)


class FakeFirebaseRef:
    def __init__(self):
        self.store = {}

    def child(self, path):
        return FakeFirebaseChild(self.store, path)


class FakeFirebaseChild:
    def __init__(self, store, path):
        self.store = store
        self.path = path

    def set(self, payload):
        self.store[self.path] = payload

    def get(self):
        return self.store.get(self.path)


def test_firebase_storage_save_retrieve_and_hash(monkeypatch):
    fake = FakeFirebaseRef()
    monkeypatch.setattr(storage, "firebase_enabled", True)
    monkeypatch.setattr(storage, "fb_db", fake)

    payload = {"access_key_hash": "hash", "data": {"pan_number": "ABCDE1234F"}}
    assert storage.save_to_firebase("VERIFY-TEST01", payload) is True
    assert storage.get_from_firebase("VERIFY-TEST01") == payload


def test_firebase_write_failure(monkeypatch):
    fake = FakeFirebaseRef()
    def failing_set(_payload):
        raise RuntimeError("mock database unavailable")
    fake.child = lambda path: type("Ref", (), {"set": failing_set, "get": lambda: None})()
    monkeypatch.setattr(storage, "firebase_enabled", True)
    monkeypatch.setattr(storage, "fb_db", fake)
    assert storage.save_to_firebase("VERIFY-FAIL01", {"data": {}}) is False


def test_production_storage_never_silently_falls_back(monkeypatch):
    monkeypatch.setattr(storage, "PRODUCTION", True)
    monkeypatch.setattr(storage, "ALLOW_LOCAL_STORAGE", False)
    monkeypatch.setattr(storage, "firebase_enabled", False)
    try:
        storage.store_result("VERIFY-NOFIRE", "ACCESS-NOFIRE", {"pan_number": "ABCDE1234F"}, "test.pdf")
        assert False, "Production storage must raise"
    except RuntimeError as error:
        assert "Persistent storage is unavailable" in str(error)


def test_verify_document_does_not_use_local_in_production(monkeypatch):
    monkeypatch.setattr(storage, "PRODUCTION", True)
    monkeypatch.setattr(storage, "ALLOW_LOCAL_STORAGE", False)
    monkeypatch.setattr(storage, "firebase_enabled", False)
    monkeypatch.setattr(storage, "_load_ledger", lambda: [])
    monkeypatch.setattr(storage, "get_blockchain_record", lambda _vid: {"exists": False})
    monkeypatch.setattr(storage, "get_from_local", lambda _vid: {"data": {"phone_number": "9876543210"}})

    result = storage.verify_document("VERIFY-NOFIRE")
    assert result["verification_status"] == "NOT_FOUND"


def test_redacted_download_requires_access_key():
    client = app.test_client()
    response = client.post("/api/redacted/VERIFY-NONE", json={})
    assert response.status_code == 401


def test_verify_endpoint_does_not_return_document_data():
    client = app.test_client()
    response = client.post("/api/verify", json={"verification_id": "VERIFY-NONE"})
    payload = response.get_json()
    assert "data" not in payload


def test_mocked_pdf_upload_complete_workflow(monkeypatch):
    def fake_extract(_path):
        return {"id_type": "PAN", "pan_number": "ABCDE1234F", "name": "Synthetic Person", "source_file": "synthetic.pdf"}

    def fake_create(source, destination, extracted, ocr_lines):
        with open(destination, "wb") as output:
            output.write(b"%PDF-synthetic-redacted")
        return {"success": True, "matched_regions": 1, "remaining_sensitive_values": 0, "output_path": destination}

    def fake_store(**kwargs):
        return {"firebase": True, "local": False, "blockchain": True, "blockchain_tx": "A" * 64, "blockchain_error": None}

    monkeypatch.setattr(app_module, "extract_id_data", fake_extract)
    monkeypatch.setattr(app_module, "create_redacted_document", fake_create)
    monkeypatch.setattr(app_module, "store_result", fake_store)

    client = app.test_client()
    response = client.post("/api/extract", data={"file": (io.BytesIO(b"%PDF-1.4 synthetic"), "synthetic.pdf")}, content_type="multipart/form-data")
    payload = response.get_json()

    assert response.status_code == 200
    assert payload["success"] is True
    assert payload["extracted"]["pan_number"] == "XXXXXXX34F"
    assert "ABCDE1234F" not in str(payload)
    assert payload["redacted_download_url"]


def test_mocked_image_upload_complete_workflow(monkeypatch):
    def fake_extract(_path):
        return {"id_type": "PAN", "pan_number": "ABCDE1234F", "source_file": "synthetic.png", "_ocr_lines": [{"text": "ABCDE1234F", "bbox": [[10, 10], [100, 10], [100, 40], [10, 40]], "confidence": 0.99}]}

    def fake_create(source, destination, extracted, ocr_lines):
        cv2.imwrite(destination, np.full((100, 200, 3), 0, dtype=np.uint8))
        return {"success": True, "matched_regions": 1, "remaining_sensitive_values": 0, "output_path": destination}

    def fake_store(**kwargs):
        return {"firebase": True, "local": False, "blockchain": True, "blockchain_tx": "B" * 64, "blockchain_error": None}

    monkeypatch.setattr(app_module, "extract_id_data", fake_extract)
    monkeypatch.setattr(app_module, "create_redacted_document", fake_create)
    monkeypatch.setattr(app_module, "store_result", fake_store)

    client = app.test_client()
    response = client.post("/api/extract", data={"file": (io.BytesIO(b"fake-png"), "synthetic.png")}, content_type="multipart/form-data")
    payload = response.get_json()

    assert response.status_code == 200
    assert payload["success"] is True
    assert payload["extracted"]["pan_number"] == "XXXXXXX34F"
    assert "ABCDE1234F" not in str(payload)
