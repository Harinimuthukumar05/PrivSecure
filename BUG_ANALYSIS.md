# BUG_ANALYSIS.md

## Critical

| File / function | Problem | Root cause | Proposed solution | Priority |
|---|---|---|---|---|
| `data_redaction_testing.py` — module startup | Missing optional API keys raised `EnvironmentError` during import. | GROQ/OCR keys were treated as mandatory for all workflows. | Make providers optional at startup and fail per operation with clear errors. | Critical |
| `app.py` — `/api/extract` | Raw extracted PII was returned and downloaded by the frontend. | API response exposed `extracted` and logged/processed sensitive values. | Return only masked field values and provide authorized document download. | Critical |
| `storage_backend.py` — `store_result` | Local JSON fallback ran even in production and could be reported as persistence. | Storage policy used backend availability instead of environment policy. | Require Firebase writes in production and make local fallback explicit opt-in. | Critical |
| `storage_backend.py` — ledger/status | Empty/unavailable ledger could look intact or connected. | `_verify_chain_integrity([])` and status always returned connected `True`. | Mark no ledger chain as non-verified and report real Firebase connectivity. | Critical |
| `data_redaction_testing.py` — document handling | Only text previews were produced; PDFs/images were not irreversibly redacted. | No document-level redaction/output validation existed. | Apply PDF redaction annotations and opaque image boxes, then validate output. | Critical |

## High

| File / function | Problem | Root cause | Proposed solution | Priority |
|---|---|---|---|---|
| `data_redaction_testing.py` — `_partial_mask` | PAN values were processed by digit-only logic. | Implemented masking from `\D`, losing alphanumeric structure. | Mask characters while preserving alphanumeric structure. | High |
| `data_redaction_testing.py` — Aadhaar extraction | Aadhaar candidates did not validate Verhoeff checksum. | Regex accepted any formatted 12-digit sequence. | Apply checksum validation and VID/context guards. | High |
| `data_redaction_testing.py` — phone regex | Hyphenated and country-code variants were missed. | Regex only accepted contiguous 10-digit numbers. | Support formatted Indian numbers and +91/91/0 prefixes. | High |
| `app.py` — upload handling | Filename/MIME/size controls were incomplete. | Only extension suffix was checked. | Add MIME allowlist, content size limit, and safe path handling. | High |
| `app.py` — error responses | Internal exceptions and paths could leak. | Responses used `str(e)` and traceback output. | Return fixed user-safe messages and log only sanitized errors. | High |
| `storage_backend.py` — Firebase initialization | Database URL was hardcoded and credentials could come from local files. | Production initialization lacked environment/project validation. | Require `FIREBASE_DATABASE_URL` and environment-appropriate credentials. | High |

## Medium

| File / function | Problem | Root cause | Proposed solution | Priority |
|---|---|---|---|---|
| `render.yaml` | Render did not install system OCR dependencies consistently. | Used a Python runtime build block without Docker system packages. | Use the Docker runtime and Dockerfile system dependencies. | Medium |
| `app.py` — CORS | CORS accepted all origins. | `CORS(app)` had no production origin policy. | Configure origins through `CORS_ORIGINS`. | Medium |
| `PrivSecureUI.html` — downloads | Downloads were text-only previews. | Frontend generated a JSON/text blob locally. | Download server-generated redacted document through the access-key route. | Medium |
| `storage_backend.py` — retrieval | Local fallback could still be consulted in production. | Retrieve logic had no environment policy. | Consult local JSON only when `ALLOW_LOCAL_STORAGE=true`. | Medium |
