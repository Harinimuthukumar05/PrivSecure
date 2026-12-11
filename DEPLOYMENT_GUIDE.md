# DEPLOYMENT_GUIDE.md

## Render Configuration

The repository uses `render.yaml` with the Docker runtime. Docker installs Tesseract, Poppler, OpenCV system libraries and Gunicorn dependencies.

## Required Environment Variables

- `ENVIRONMENT=production`
- `MAX_UPLOAD_MB=20`
- `GROQ_API_KEY=<Groq API key>`
- `OCR_SPACE_API_KEY=<OCR.space API key>`
- `FIREBASE_CREDENTIALS=<full Firebase service-account JSON string>`
- `FIREBASE_DATABASE_URL=https://<project-id>-default-rtdb.<region>.firebasedatabase.app`
- `FIREBASE_PROJECT_ID=<Firebase project ID>`
- `CORS_ORIGINS=<allowed frontend origin>`
- `ALLOW_LOCAL_STORAGE=false`

For local development, `ALLOW_LOCAL_STORAGE=true` may intentionally enable `local_results.json`. Production should never enable it as the authoritative fallback.

## Firebase Setup

1. Create or select a Firebase project.
2. Enable Realtime Database.
3. Create a service account and copy its JSON contents into the `FIREBASE_CREDENTIALS` Render secret.
4. Set `FIREBASE_DATABASE_URL` to the Realtime Database URL for the same project.
6. Set `FIREBASE_PROJECT_ID` to the same Firebase project.
7. Do not commit `serviceAccountKey.json` or private keys.

## Realtime Database Rules

Use default-deny client rules; the Flask service account Admin SDK bypasses these rules but must not be exposed to browsers:

```json
{
  "rules": {
    ".read": false,
    ".write": false,
    "id_extractions": {
      ".read": false,
      ".write": false
    },
    "ledger": {
      ".read": false,
      ".write": false
    }
  }
}
```

Only server-side Firebase Admin SDK access should read or write these paths. Configure Firebase Authentication or server-side sessions before adding browser Firebase SDK access. The existing access-key hash provides document retrieval authorization at the API layer but is not a replacement for a user authentication system.

## Build and Start

Build command is handled by the Dockerfile:

```text
docker build -t privsecure .
```

Start command:

```text
gunicorn app:app --bind 0.0.0.0:$PORT
```

The Dockerfile also provides this command.

## Render Steps

1. Push the reviewed branch yourself; do not commit secrets.
2. Create a Render Web Service using this repository.
3. Select Docker runtime. `render.yaml` can provide Blueprint configuration.
4. Add environment variables and secrets.
5. Deploy and wait for `/api/status` to become healthy.

## Post-Deployment Verification

1. Open `/api/status` and confirm the server responds.
2. Confirm `firebase_enabled` is `true` in the status response.
3. Upload a synthetic document through `/api/extract`.
4. Confirm the response is masked and redaction validation succeeded.
5. Download through `/api/redacted/<verification_id>` using the access key.
6. Re-extract text from the downloaded PDF and confirm known synthetic values are absent.
7. Test verification and retrieval with the issued credentials.

## Common Errors

- `FIREBASE_DATABASE_URL is not configured`: set the exact Realtime Database URL.
- Firebase credentials unavailable: set `FIREBASE_CREDENTIALS` or mount a non-production service account file locally only.
- `Persistent storage is unavailable`: Firebase credentials/database connectivity failed. Production does not silently use local storage.
- OCR/API key missing: configure the provider key; Groq and OCR.space failures are reported rather than silently treated as successful OCR.
- Missing Tesseract/Poppler: verify the Docker runtime image built successfully and system packages are present.
- 413 upload: increase or correct `MAX_UPLOAD_MB`; validate file size before uploading.
