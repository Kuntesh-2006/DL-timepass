# SFT Dataset Quality & Distribution Report (Gate G3)

## 1. Executive Summary
- **Total Validated Records:** `10,000` records
- **Train Partition:** `9,000` records (90.0%)
- **Validation Partition:** `1,000` records (10.0%)
- **Faculty Review Sample:** `906` records (10.0% of synthetic data)
- **Anti-Leakage Audit Status:** ✅ **PASS** (0 collisions, Max Jaccard 0.1500)

## 2. Category Share Compliance Table
| Category | Mandated Minimum Share | Actual Record Count | Actual Share | Gate Status |
| :--- | :---: | :---: | :---: | :---: |
| `definition_explanation` | `20%` | `2,000` | `20.0%` | ✅ PASS |
| `comparison` | `10%` | `1,000` | `10.0%` | ✅ PASS |
| `application_diagnosis` | `20%` | `2,000` | `20.0%` | ✅ PASS |
| `calculation` | `10%` | `1,000` | `10.0%` | ✅ PASS |
| `grounded_qa` | `15%` | `1,500` | `15.0%` | ✅ PASS |
| `refusal_insufficiency` | `10%` | `1,000` | `10.0%` | ✅ PASS |
| `tool_agent_traces` | `15%` | `1,500` | `15.0%` | ✅ PASS |

## 3. Data Integrity & Validation Diagnostics
- **Raw Candidates Generated:** `11,450`
- **Validation Passed:** `11,448` (100.0% of valid candidates)
- **Exact Duplicates Suppressed:** `701`
- **Zero PII Violations:** `0` detected across email, phone, SSN patterns

## 4. Anti-Leakage Audit (Frozen Benchmark Isolation)
- **Frozen Benchmark Items Audited:** `500`
- **Exact Hash Collisions:** `0`
- **Maximum 5-gram Jaccard Similarity:** `0.1500` (Threshold < 0.40)
