# FIXES_IMPLEMENTED.md

## Detection and Redaction

- `data_redaction_testing.py` — `AADHAAR_RE`, `extract_aadhaar_contextual`, `validateVerhoeff`: added formatted Aadhaar matching and Verhoeff checksum validation.
- `data_redaction_testing.py` — `PHONE_RE`: supports +91, 91, 0, spaces and hyphens.
- `data_redaction_testing.py` — `_partial_mask`, `redact_sensitive_fields`: PAN and alphanumeric values retain structure instead of being digit-masked.
- `data_redaction_testing.py` — `EMAIL_RE`: generic email pattern is available for PII checks; existing document field filtering still excludes unapproved email output.
- `data_redaction_testing.py` — `create_redacted_document`: creates irreversible PDF redactions or opaque image boxes and validates the output.
- `data_redaction_testing.py` — extraction metadata: records OCR confidence and uncertainty warnings internally.

## Storage and Verification

- `storage_backend.py` — startup: reads `FIREBASE_DATABASE_URL`, `FIREBASE_SERVICE_ACCOUNT`, `ENVIRONMENT`, `APP_ENV`, and `RENDER` instead of relying on a hardcoded URL.
- `storage_backend.py` — `store_result`: production requires Firebase persistence and does not silently report success for failed writes.
- `storage_backend.py` — `save_to_local`, `retrieve_result`: local storage is opt-in through `ALLOW_LOCAL_STORAGE` and disabled by default in production.
- `storage_backend.py` — `get_blockchain_status`, `_verify_chain_integrity`: empty ledger and unavailable database are not reported as verified integrity.

## API and Privacy

- `app.py` — `/api/extract`: normal upload responses contain masked fields, not raw extracted PII.
- `app.py` — `/api/redacted/<verification_id>`: redacted downloads require the access key.
- `app.py` — upload handling: enforces MIME allowlist, extension allowlist, maximum size and safe filenames.
- `app.py` — CORS and error handling: configurable origins and sanitized API errors.
- `app.py` — temporary files: originals are deleted in `finally`; redacted files are kept in a temporary output directory until access.

## Deployment and Testing

- `render.yaml`: changed to Docker runtime and health check.
- `Dockerfile`: already installs Tesseract and Poppler and provides gunicorn port binding.
- `requirements.txt`: added pytest and existing runtime dependencies remain unchanged.
- `tests/test_privsecure.py`: added synthetic detection, masking, PDF/image redaction and API tests.
