# Security & Data Protection Guide

This document outlines the security controls, privacy protections, and safety guardrails built into the platform.

---

## 1. Security Overview & Controls

| Protection | How it Works | Where it Lives |
|---|---|---|
| **API Authentication** | Checks `Authorization: Bearer` or `X-API-Key` headers. | `app/api/deps.py` |
| **Rate Limiting** | Prevents API flooding and brute force attacks (e.g. 120 req/min). | `app/api/rate_limit.py` |
| **Upload Safety** | Sanitizes file names to prevent path traversal (`../`) attacks. | `app/ingestion/loader.py` |
| **File Size Limits** | Enforces maximum upload file size limits. | `app/api/ingestion.py` |
| **Prompt Injection Protection** | Screens input queries and treats document context as data, not commands. | `app/guardrails/prompt_injection.py` |
| **PII Data Masking** | Automatically scrubs sensitive data (emails, SSNs, phone numbers). | `app/guardrails/output_guardrails.py` |
| **Grounding Enforcement** | Replaces answers that lack matching document sources with a clear refusal. | `app/guardrails/output_guardrails.py` |

---

## 2. Input & Output Safety Guardrails

### 2.1 Input Guardrail
- Checks user questions for prompt injection attempts or system instructions override.
- Limits maximum input text length to prevent memory overload.

### 2.2 Output Guardrail & PII Masking
- Automatically scrubs sensitive data like credit card numbers, phone numbers, and emails from both the **generated answer** and the **returned document sources**.
- Verifies that every generated answer is backed by retrieved text chunks from PGVector.

---

## 3. Production Deployment Security Checklist

Before deploying to production:
- [x] Set `.env` file to production mode (`ENVIRONMENT=production`).
- [x] Change the default API key from `dev-local-key-please-change` to a strong random key.
- [x] Restrict `CORS_ORIGINS` to trusted frontend URLs (e.g. `http://localhost:3005`).
- [x] Ensure `.env` is never committed to Git repository (included in `.gitignore`).
