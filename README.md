# MULEGUARD AI

**An AI-assisted financial crime intelligence and mule-account detection platform for transaction analysis, behavioural risk assessment, network intelligence, and evidence-driven investigations.**

MULEGUARD AI combines out-of-core DuckDB/Parquet analytics, exact Leave-One-Account-Out (LOAO) peer cohorts, coordinated shared-counterparty network discovery, provenance-tagged `explain_v2` evidence dossiers, and an institutional React + TypeScript investigation workbench — tested on the real **National Fraud Prevention Challenge (NFPC) Phase 1** dataset (`7,424,845` transactions, `40,038` accounts, `101,837` counterparties).

> **Research & Triage Scope:** MULEGUARD AI is a **local single-investigator triage workbench** (no auth/RBAC/TLS). Model outputs are **uncalibrated ranking scores**, not confirmed probabilities of guilt or automated enforcement decisions. Human review is required before any escalation.

---

## 1. The Problem

Money-mule activity is rare (`263 / 24,023` training accounts, `1.095%`) and often coordinated across multiple accounts. Inspecting single transfers in isolation misses shared-counterparty structure, while naive volume-based rules disproportionately flag legitimate high-throughput accounts. Investigators need:

1. **Leakage-safe account prioritisation** separating training validation (`cv_oof`) from unlabelled test predictions (`frozen_baseline_v1`).
2. **Behavioural & peer context** (LOAO robust median/MAD deviations, dormancy/burst shifts, pass-through proximity, amount bands).
3. **Coordinated candidate networks** on the true bipartite ledger (`ACCT_* <-> CP_*`), never treating counterparties as bank accounts.
4. **Traceable, honest evidence** distinguishing observed facts, computed indicators, model outputs, analytical interpretations, and data quality warnings.

---

## 2. Architecture

```text
Raw NFPC CSVs (read-only, outside Git)
   └─► DuckDB Out-of-Core ETL (`src/aml/nfpc_data.py`, `nfpc_features.py`)
         ├─► transactions.parquet (7.42M rows, ZSTD)
         └─► account_features.parquet (40,038 × 118, zero leaky cols)
               ├─► Phase 5.1 Network Engine (`src/aml/nfpc_network.py`)
               ├─► Phase 5A Intelligence Engine:
               │     • Flow Intelligence (`src/aml/nfpc_flow.py`)
               │     • Behavioural Patterns & LOAO Peers (`src/aml/nfpc_patterns.py`)
               │     • Cluster Co-activity & Risk (`src/aml/nfpc_cluster_risk.py`)
               │     • Evidence & Occlusion v2 (`backend/explain_v2.py`)
               └─► Frozen HGB Models (`D:\MULEGUARD_DATA\nfpc\models\*.joblib`)
                         │
                         ▼
FastAPI Backend (`backend/main.py`, `backend/intelligence.py`, SQLite case store)
   • 19 core endpoints + 12 Phase 5B `/api/intelligence/*` endpoints
   • DuckDB 1 GB cap, parameterized SQL, regex ID guards, formula-safe CSV export
                         │
                         ▼
React + TypeScript + Vite Dashboard (`frontend/`)
   • 11 pages: Start Here Walkthrough, Overview, Suspicious Accounts,
     Account Investigation, Flow & Evidence Lab, Network Explorer (Cytoscape.js),
     Coordinated Networks (+ embedded mini-graph & comparison), Detection Centre,
     Intelligence Overview, Investigation Reports, Dataset Management
```

---

## 3. Verified NFPC Phase 1 Results (Retrospective, Train-Only)

All metrics below are computed strictly on the `24,023` labelled training accounts (`263` mules, `1.095%` base rate). Test labels (`16,015` accounts) are unavailable locally and were never accessed. Local `train_labels.csv` omits `suspicious_start`/`suspicious_end`, so temporal IoU is unavailable.

### Account-Level Frozen Baseline (`hgb_all_114_v1`, 5-fold customer-grouped CV)
- **5-fold mean ± std:** `ROC-AUC 0.9001 ± 0.0205`, `PR-AUC 0.5954 ± 0.0442`, `F1 0.6162`.
- **Pooled `cv_oof`:** `ROC-AUC 0.8991`, `PR-AUC 0.5901`, `F1 @ 0.5 = 0.6185`.
- **Top 1% budget (`k = 240`):** `160` TP · Precision **`66.67%`** · Recall **`60.84%`** (**`60.90×`** lift).
- **Top 5% budget (`k = 1,201`):** `207` TP · Precision **`17.24%`** · Recall **`78.71%`** (**`15.74×`** lift).

### Phase 5A Intelligence Indicators (Univariate, Train-Only)
- `distinct_cp_branch_z` (LOAO branch peer): **`AUC 0.7974`** (`>= 2.0` → **`10.08×`** enrichment, `17/154`).
- `distinct_cp_cnt_peer_z`: **`AUC 0.7860`**.
- `band_40k_50k_share` / `band_45k_50k_share`: **`AUC 0.7283`** / **`0.7137`** (`>= 0.25` → **`4.26×`**).
- `pass_through_ratio_window`: `168h` **`AUC 0.7192`** (`3.35×` at `>= 0.70`), `24h` **`0.7087`** (`3.19×`).
- **Honest weak/null indicators:** `reactivation_count_90d >= 1` (`0.91×`), `same_day_multi_debit >= 3` (`1.04×`), `tx_cnt_branch_z >= 2.0` (`0.66×`).

### Coordinated Candidate Networks (`src/aml/nfpc_network.py` + `nfpc_cluster_risk.py`)
- **`min_shared_cp >= 3` (high-precision tier):** `51` multi-account components, `90` edges, Louvain 5-seed ARI **`1.0000`**, top-20 clusters hold **`16/35` (`45.71%`)** training mules, priority correlation **`r = 0.6833`, `p = 0.00899`** (`1,000` permutations).
- **`min_shared_cp >= 2` (exploratory tier):** `959` components, `5,693` edges, honest negative priority correlation (`r = -0.0922`, `p = 0.972`).

### Performance & Runtime (CPU-Only Laptop, `7.8 GB` RAM)
- Phase 5A full real-data pipeline (`7.42M` txns): `92.61 s`, Win32 peak RSS `1,178.01 MB`.
- Phase 5B live API benchmark (`15/15` HTTP `200`): `9.81 s`, peak RSS **`424.0 MB`** (`overview` warm `2.89 ms`, `account_intel` warm `285 ms`, `bipartite_path_4hop` `442 ms`, `10/10` top-`cv_oof` accounts carry real `TXN_*` IDs and grouped occlusion attributions).

*(Legacy synthetic & IBM HI-Small modules remain intact under `src/aml/` with full test coverage; see [`docs/aml_design.md`](docs/aml_design.md).)*

---

## 4. Tech Stack

- **Data & ML:** Python `3.12`, DuckDB `2.0`, Pandas, NumPy, SciPy, NetworkX (Louvain & connected components), scikit-learn (`HistGradientBoostingClassifier`), Joblib.
- **Backend:** FastAPI, Uvicorn, Pydantic, SQLite (case notes & run metadata).
- **Frontend:** React `18`, TypeScript, Vite `6`, Tailwind CSS `4`, Recharts, Cytoscape.js, Lucide React, Vitest.

---

## 5. Quickstart (Local Development)

### Prerequisites
- Python `3.12+` (or `uv`)
- Node.js `18+` & `npm`

### 1. Install Backend & Test Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[api,dev]"
```

### 2. Configure Data Directories (Optional for Running Full NFPC Dashboard)
Set environment variables if your derived/raw NFPC directories differ from defaults:
```bash
MULEGUARD_DATA_DIR=/path/to/muleguard_data/nfpc
MULEGUARD_RAW_DIR=/path/to/EDA-Phase-1
```
Raw datasets, Parquet caches, SQLite databases, and `.joblib` models are **strictly git-ignored**. Without external NFPC data, the complete test suite still runs cleanly on self-contained synthetic fixtures.

### 3. Run Backend & Frontend
```bash
# Terminal 1 — FastAPI (localhost only)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React/Vite dev server
cd frontend && npm install && npm run dev
```
Open **`http://127.0.0.1:5173`** and click **Start Here (Tour)** for a 7-step judge walkthrough. API docs are served at **`http://127.0.0.1:8000/docs`**.

---

## 6. Reproducing Tests, Lint & Validation

```bash
# Backend & AML suite (no external dataset required)
ruff check .
python -m compileall -q src tests scripts backend
pytest -q

# Frontend checks
cd frontend
npm run typecheck
npm run test
npm run build
```

Offline real-data reproduction (requires local NFPC Phase 1 CSVs):
```bash
python scripts/train_nfpc_model.py
python scripts/validate_phase5_network.py
PYTHONPATH=. python scripts/validate_phase5_intelligence.py
PYTHONPATH=. python scripts/benchmark_phase5_complete.py
```

---

## 7. Security & Anti-Leakage Discipline

- **Quarantined fields (never used in features/inference/clustering):** `is_mule`, `mule_flag_date`, `alert_reason`, `flagged_by_branch`, `freeze_date`, `unfreeze_date`, `account_status`.
- **SQL & Path Safety:** Parameterized DuckDB/SQLite queries, strict regex validation on `ACCT_*`/`CP_*`/`COMP_*` identifiers, no arbitrary file reads, no local Windows paths in API JSON.
- **CSV Safety:** Every exported CSV cell passes through `csv_safe_cell()` to neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`).
- **Bounded Graph Queries:** Subgraph explorer (`<= 250` nodes, `<= 400` edges), shortest-path finder (`<= 4` hops).
- **Localhost Only:** Default CORS restricted to `localhost:5173` / `127.0.0.1:5173`; no credentials or TLS/auth layer.

---

## 8. Known Limitations

1. **Temporal proximity ≠ direct fund tracing:** NFPC is a single-entry ledger without direct `ACCT -> ACCT` settlement linkage; pass-through pairings reflect temporal/amount proximity only.
2. **Retrospective train-only evaluation:** No test labels or `suspicious_start`/`suspicious_end` intervals are available locally.
3. **Sparse branch cohorts:** `39,807 / 40,038` accounts fall back from exact `branch_code` to `(currency, rural_branch, product_family)` under `branch_min_peer_size = 10`.
4. **Noisy `min_shared_cp=2` tier:** Priority scoring is statistically significant at `min_shared_cp >= 3` (`p = 0.00899`), not at `min_shared_cp >= 2` (`p = 0.972`).
5. **Single-investigator workstation:** Not hardened for multi-user public internet deployment (no auth/RBAC/TLS).
