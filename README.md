# MULEGUARD AI

**Intelligent Financial Crime Detection & Investigation Platform**

An AI-assisted financial crime intelligence and mule-account detection platform for transaction analysis, behavioural risk assessment, network intelligence, and evidence-driven investigations — validated on the **National Fraud Prevention Challenge (NFPC) Phase 1** dataset (`7,424,845` transactions, `40,038` accounts, `101,837` counterparties).

> **Research & Triage Scope:** MULEGUARD AI operates in **NFPC Research / Local Workstation Mode** (single-user, localhost-only, no auth/RBAC/TLS). It is **not** a production banking deployment or regulatory compliance system. Model scores are **uncalibrated ranking signals**, never probabilities of guilt or automated enforcement triggers.

---

## 1. Problem Statement

Money-mule activity is rare (`263 / 24,023` labelled training accounts, `1.095%`) and often coordinated across multiple accounts. Inspecting single transfers in isolation misses shared-counterparty structure, while naive volume rules disproportionately flag legitimate high-throughput accounts. Investigators need:

1. **Leakage-safe account ranking** separating training out-of-fold scores (`cv_oof`) from unlabelled test predictions (`frozen_baseline_v1`).
2. **Behavioural & peer context** (Leave-One-Account-Out robust median/MAD z-scores, pass-through proximity, monthly bursts, amount bands).
3. **Bipartite network discovery** (`ACCT_* <-> CP_*`, never treating counterparty IDs as bank accounts).
4. **Traceable evidence & case workflow** separating observed facts, computed indicators, model outputs, and analyst interpretations.

---

## 2. System Architecture & Data Engineering Pipeline

```text
Raw NFPC CSVs (read-only, outside Git)
   └─► DuckDB Out-of-Core ETL (1 GB memory cap, 2 threads; src/aml/nfpc_data.py, nfpc_features.py)
         ├─► transactions.parquet (7,424,845 rows, ZSTD; 36,527 reversals separated)
         └─► account_features.parquet (40,038 × 118 cols; 433 zero-tx preserved; zero leaky cols)
               ├─► Phase 5.1 Bipartite Network Engine (src/aml/nfpc_network.py)
               ├─► Phase 5A Intelligence Engine:
               │     • Flow Proximity & Holding Gaps (src/aml/nfpc_flow.py)
               │     • Behavioural Patterns & LOAO Peers (src/aml/nfpc_patterns.py)
               │     • Temporal Co-Activity & Cluster Risk (src/aml/nfpc_cluster_risk.py)
               │     • Provenance & Grouped Occlusion v2 (backend/explain_v2.py)
               └─► Frozen HGB Models (D:\MULEGUARD_DATA\nfpc\models\*.joblib)
                         │
                         ▼
FastAPI Backend (backend/main.py, backend/intelligence.py, SQLite case/activity store)
                         │
                         ▼
React + TypeScript + Vite Investigation Workbench (frontend/)
```

---

## 3. ML Benchmark Comparison (Retrospective, Train-Only)

Evaluated strictly on the **`24,023` labelled training accounts (`263` mules, `1.095%` base rate)** using identical 5-fold `StratifiedGroupKFold(customer_id)` splits (`seed=42`). Test accounts (`16,015`) have no local labels and are excluded.

> **Metric Definitions (kept strictly separate):**
> - **Fold Mean ± Std:** Average across the 5 validation folds (`~4,805` accounts / `~53` mules per fold; Top 1% = `~48` accounts/fold).
> - **Pooled OOF:** Computed across all `24,023` concatenated out-of-fold predictions; **Pooled Top 240** = top `240` accounts (~1% of `24,023`).
> - **Rules Tie Handling & Threshold Origin:** `rules_heuristic_3` uses fixed unfitted domain thresholds (`60` CPs, `0.25` near-50k share, `10` pass-throughs; never fitted on training labels), yielding **`7,891` distinct scores** across `24,023` accounts with deterministic `(-score, account_id)` tie-breaking (`1` account at Top-240 boundary `0.75617`; `1,084` accounts `>= 0.5`).

| Model / Baseline | Fold Mean ROC-AUC | Fold Mean PR-AUC | Fold Top 1% Recall | Fold Top 1% Precision | Pooled OOF ROC-AUC | Pooled OOF PR-AUC | Pooled Top 240 Mules (Prec / Lift) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dummy Stratified** | `0.4967 ± 0.0040` | `0.0110 ± 0.0001` | `0.38% ± 0.77%` | `0.42% ± 0.83%` | `0.4967` | `0.0109` | `1 / 240` (`0.4%` / `0.38×`) |
| **Rules Heuristic (3 signals)** | `0.8017 ± 0.0415` | `0.0613 ± 0.0130` | `4.17% ± 2.45%` | `4.58% ± 2.70%` | `0.8021` | `0.0584` | `11 / 240` (`4.6%` / `4.19×`) |
| **Logistic Regression (114)** | `0.8827 ± 0.0203` | `0.4066 ± 0.0677` | `44.09% ± 2.97%` | `48.12% ± 3.55%` | `0.8814` | `0.3900` | `113 / 240` (`47.1%` / `43.0×`) |
| **HGB All Features (114)** | **`0.9001 ± 0.0205`** | `0.5954 ± 0.0442` | `61.59% ± 5.66%` | `67.50% ± 6.26%` | **`0.8991`** | **`0.5901`** | **`160 / 240`** (`66.7%` / `60.9×`) |
| **HGB No Balances (108)** | `0.8943 ± 0.0257` | **`0.5956 ± 0.0533`** | **`62.34% ± 7.28%`** | **`68.33% ± 8.05%`** | `0.8933` | **`0.5901`** | `159 / 240` (`66.3%` / `60.5×`) |

*(Note: Training time for the 5-fold ML suite was not stored per-model in `nfpc_baseline_results.json`; the full offline benchmark + artifact run completed in `73 s`.)*

---

## 4. Graph Counterparty Similarity & ML Overlap (Train-Only)

All 4 edge similarity metrics are evaluated on the **same bipartite shared-counterparty universe** (`min_shared_cp=2`: `5,693` edges, `959` components, `3,648` training accounts covered; `min_shared_cp=3`: `90` edges, `51` components, `41` training accounts covered). Denominators reflect **labelled training accounts only**; recall is measured against all `263` labelled training mules.

> **Statistical Note:** At `min_shared_cp >= 3`, a difference of 1 mule (`15/35` vs `16/32`) does **not** establish statistical superiority between similarity weightings.

| Tier & Similarity Metric | Top 20 Clusters (`Mules / Train Accts`, Prec) | Top 100 Train Accts (`Mules`, Prec, Lift) | Top 240 Train Accts (`Mules`, Prec, Recall/263, Lift) |
| --- | ---: | ---: | ---: |
| `min_shared_cp=3` · **shared_cp_cnt** | `15 / 35` (`42.9%`) | `20 / 41`* (`48.8%`, `44.6×`) | `20 / 41`* (`48.8%`, `7.6%`, `44.6×`) |
| `min_shared_cp=3` · **jaccard** | `16 / 36` (`44.4%`) | `20 / 41`* (`48.8%`, `44.6×`) | `20 / 41`* (`48.8%`, `7.6%`, `44.6×`) |
| `min_shared_cp=3` · **adamic_adar** | `16 / 32` (`50.0%`) | `20 / 41`* (`48.8%`, `44.6×`) | `20 / 41`* (`48.8%`, `7.6%`, `44.6×`) |
| `min_shared_cp=3` · **resource_allocation** | `16 / 32` (`50.0%`) | `20 / 41`* (`48.8%`, `44.6×`) | `20 / 41`* (`48.8%`, `7.6%`, `44.6×`) |
| `min_shared_cp=2` · **shared_cp_cnt** | `116 / 2,393` (`4.8%`) | `20 / 100` (`20.0%`, `18.3×`) | `26 / 240` (`10.8%`, `9.9%`, `9.9×`) |
| `min_shared_cp=2` · **jaccard** | `1 / 17` (`5.9%`) | `14 / 100` (`14.0%`, `12.8×`) | `14 / 240` (`5.8%`, `5.3%`, `5.3×`) |
| `min_shared_cp=2` · **adamic_adar** | `4 / 25` (`16.0%`) | **`23 / 100`** (`23.0%`, `21.0×`) | **`35 / 240`** (`14.6%`, `13.3%`, `13.3×`) |
| `min_shared_cp=2` · **resource_allocation** | `4 / 25` (`16.0%`) | **`23 / 100`** (`23.0%`, `21.0×`) | `31 / 240` (`12.9%`, `11.8%`, `11.8×`) |

*\*Only `41` training accounts exist in the `min_shared_cp >= 3` backbone.*

### ML (`HGB-114 Top 240`) vs Graph (`Adamic-Adar min_shared_cp=2 Top 240`) Overlap
Evaluated on the **same `24,023` eligible training accounts (`263` mules)**:

| Subset | Accounts Reviewed | Mules Identified | Precision | Recall (of 263) | Lift |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ML Top 240 (`hgb_all_114`)** | `240` | `160` | `66.67%` | `60.84%` | `60.90×` |
| **Graph Top 240 (`adamic_adar`)** | `240` | `35` | `14.58%` | `13.31%` | `13.32×` |
| **Overlap (In Both Lists)** | `39` | `33` | `84.62%` | `12.55%` | `77.29×` |
| **ML Only / Graph Only** | `201` / `201` | `127` / **`2`** | `63.18%` / `1.00%` | `48.29%` / **`0.76%`** | — |
| **Combined Unique Union** | `441` | `162` | `36.73%` | `61.60%` | `33.55×` |

**Honest Interpretation:** `Adamic-Adar` alone delivers `13.32×` lift, and `33/35` of its Top-240 mules are already captured by `HGB-114` (which already ingests `shared_cp_cnt` and `two_hop_peer_acct_cnt`). Reviewing the extra `201` graph-only accounts yields `2` incremental mules (`+0.76 pp` recall), so graph clustering is most valuable for **cluster triage & explainability** (`16/32` mule density at `min_shared_cp=3`) rather than replacing supervised ML ranking.

### Fixed-Budget Graph Reranking Experiment (`Budget = 240`, Same `24,023` Accounts)
| Queue Strategy | Mules Captured | Precision | Recall (of 263) | Lift | ML Mules Displaced | Net Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ML Top 240 (Baseline)** | `160` | `66.67%` | `60.84%` | `60.90×` | `0` | `0` |
| **ML Top 200 + Graph 40** | `145` | `60.42%` | `55.13%` | `55.19×` | `15` | `-15` |
| **ML Top 190 + Graph 50** | `143` | `59.58%` | `54.37%` | `54.43×` | `17` | `-17` |
| **ML Top 150 + Graph 90** | `127` | `52.92%` | `48.29%` | `48.34×` | `33` | `-33` |

*Conclusion:* Displacing ML queue slots with graph-only candidates **degrades** fixed-budget capture at every tested split (`-15` to `-33` mules). Graph intelligence is therefore positioned strictly for investigation corroboration and cluster context.

### Review Capacity Analysis & Customer-Clustered Bootstrap 95% CIs (`n=1,000`, `24,005` `customer_id` clusters)
- **HGB-114 Clustered 95% CI:** ROC-AUC `[0.8716, 0.9263]` · PR-AUC `[0.5306, 0.6487]` *(pooled OOF evaluation uncertainty, not fold retraining variance)*
- **HGB-108 (No Balances) Clustered 95% CI:** ROC-AUC `[0.8656, 0.9219]` · PR-AUC `[0.5282, 0.6509]`
- **HGB-114 Review Capacity:** `Top 50`: `44/50` (`88.0%` prec, `16.7%` rec, `80.4×` lift) · `Top 100`: `80/100` (`80.0%` prec, `30.4%` rec, `73.1×` lift) · `Top 240`: `160/240` (`66.7%` prec, `60.8%` rec, `60.9×` lift) · `Top 500`: `192/500` (`38.4%` prec, `73.0%` rec, `35.1×` lift).

---

## 5. Investigation Workflow & Technology Stack

**Primary Workflow:** `DETECT → ANALYZE → CONNECT → INVESTIGATE → REPORT`
1. **Overview & Platform Guide:** Operating mode (`NFPC RESEARCH`), dataset coverage, separate `cv_oof` vs `frozen_baseline_v1` distributions, 8-step judge walkthrough.
2. **Detection Centre:** Run inference on frozen models, inspect exact `cv_oof` ROC/PR curves, and compare the 5-model & 4-similarity benchmarks.
3. **Suspicious Accounts → Account Investigation:** Search/filter separate populations, inspect measured evidence vs interpretations, monthly activity, case status, analyst notes, and SQLite investigation activity history.
4. **Flow & Evidence Lab + Network Explorer + Coordinated Networks:** Inspect Sankey aggregate flows, 7×24 activity heatmaps, grouped feature-occlusion deltas, bounded Cytoscape subgraphs (`<= 250` nodes), and 4-hop bipartite paths.
5. **Investigation Reports:** Export Markdown, JSON, and formula-safe CSV dossiers.

**Stack:** Python `3.12`, DuckDB `2.0`, Pandas, NumPy, SciPy, NetworkX, scikit-learn, Joblib, FastAPI, Uvicorn, Pydantic, SQLite, React `18`, TypeScript, Vite `6`, Tailwind CSS `4`, Recharts, Cytoscape.js, Vitest.

---

## 6. Research Limitations & Disclosures

1. **Retrospective evaluation:** All metrics reflect historical `2020–2025` NFPC training accounts; prospective deployment performance is unverified.
2. **Transductive graph features:** `shared_cp_cnt` and `two_hop_peer_acct_cnt` in `account_features.parquet` were computed across all `40,038` accounts (no labels used, but test-account counterparties are visible prior to CV splitting).
3. **Missing temporal labels:** Local `train_labels.csv` omits `suspicious_start`/`suspicious_end`, so temporal IoU cannot be evaluated locally.
4. **Uncalibrated scores:** Model outputs are class-weighted ranking scores, not calibrated probabilities or proof of criminal activity.
5. **Branch fallback (`99.42%`):** `39,807 / 40,038` accounts fall back from exact `branch_code` to `(currency, rural_branch, product_family)` under `branch_min_peer_size=10`.
6. **Research-only & localhost-only:** Single-user workstation mode (`127.0.0.1`), no auth/RBAC/TLS, not hardened for production or regulatory compliance.
7. **Case activity history:** `case_events` in SQLite records local investigation activity (`CASE_STATUS_UPDATED`, `ANALYST_NOTE_ADDED`, `REPORT_EXPORTED`) and is **not** a cryptographic or immutable audit log.
8. **Temporal proximity ≠ fund tracing:** Single-entry NFPC ledger pairings cannot prove identical funds moved between counterparties.

---

## 7. Reproducibility & Demo Instructions

```bash
# 1. Install backend + test dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[api,dev]"

# 2. Run verification suites (works without external NFPC data)
ruff check .
python -m compileall -q src tests scripts backend
pytest -q
cd frontend && npm install && npm run typecheck && npm run test && npm run build

# 3. Launch live demo (set MULEGUARD_DATA_DIR / MULEGUARD_RAW_DIR if non-default)
uvicorn backend.main:app --host 127.0.0.1 --port 8000
cd frontend && npm run dev -- --host 127.0.0.1 --port 5173
```

Open **`http://127.0.0.1:5173`** → click **Start Here (Tour)** → inspect **`ACCT_044172`** and **`COMP_00001`**. Offline real-data benchmarks: `scripts/train_nfpc_model.py`, `scripts/validate_phase5_intelligence.py`, `scripts/benchmark_counterparty_similarity.py`.
