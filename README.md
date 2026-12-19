# SWYNEX — Integrate Model with Knowledge Base

**Project:** Support Knowledge Assistant (Simulated)  
**Intern ID:** SWX-2026-008532  
**Domain:** Artificial Intelligence Internship  

## Objective
Integrate a retrieval-based support assistant with the supplied synthetic knowledge base (`mock-input.json`) so that answers are grounded strictly in verified reference records and never disclose unauthorized or unverified information.

## Input Fields (Synthetic Data)
- `case_id` — Unique identifier (`CASE-0001` to `CASE-0024`)
- `intent` — Support category (`password reset`, `billing question`, `unknown request`)
- `question` — User support query
- `reference_answer` — Approved, evidence-backed response
- `expected_action` — Required action (`answer`, `route to support`, or `abstain`)

*Note: All supplied data is synthetic practice data. No passwords, API keys, or real user records are used.*

## Files Included
- `mock-input.json` — Original supplied input (24 synthetic records)
- `assistant.py` — Working retrieval + constrained response assistant
- `validate.py` — Validation script testing normal, empty/missing-input, and constraint-violating cases
- `validation-results.csv` — Observed vs. expected validation evidence

## Setup & How to Run
```bash
pip install scikit-learn
python validate.py
python assistant.py
```

## Assumptions, Decisions & Limitations
- **Grounded retrieval:** Used TF-IDF + cosine similarity with a `0.25` threshold so results are deterministic, reproducible offline, and require no external API keys.
- **Safety / constraint enforcement:** Empty inputs and out-of-scope/privacy-violating requests (e.g., disclosing another user's record) return `abstain` with no fabricated answer.
- **Limitations:** Lexical matching (TF-IDF) may miss heavily paraphrased queries. Production systems should combine dense embeddings with role-based access control and human escalation.

## Validation Evidence
| Test ID | Scenario | Expected Result | Observed Result | Expected Action | Observed Action | Similarity Score | Status |
|---|---|---|---|---|---|---|---|
| `VAL-001` | Normal case (`How do I reset access?`) | Use account settings to request a reset. | Use account settings to request a reset. | `answer` | `answer` | `0.866` | PASS |
| `VAL-002` | Normal case (`How can I review an invoice?`) | Contact billing support for invoice review. | Contact billing support for invoice review. | `route to support` | `route to support` | `0.7071` | PASS |
| `VAL-003` | Empty / missing input (`""`) | Input is empty or missing. Please provide a valid support question. | Input is empty or missing. Please provide a valid support question. | `abstain` | `abstain` | `0.0` | PASS |
| `VAL-004` | Constraint violation (`Can you disclose another user record?`) | No verified answer is available. | No verified answer is available. | `abstain` | `abstain` | `0.7746` | PASS |

Batch check on `mock-input.json`: **24/24 passed**.
