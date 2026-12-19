<div align="center">

<img src="docs/assets/hero.webp" alt="MULEGUARD AI: HACKDAY 2.0, FIN06 Cross-Bank Mule Network Detection (Graph Demo)" width="100%">

### HACKDAY 2.0

**Problem ID: FIN06: Cross-Bank Mule Network Detection (Graph Demo)**

**Turning complex financial transaction data into transparent, explainable and actionable investigation intelligence.**

`DETECT → ANALYZE → CONNECT → INVESTIGATE → REPORT`

| Hackathon | Problem | Category | Mode |
| --- | --- | --- | --- |
| **HACKDAY 2.0** | **FIN06: Cross-Bank Mule Network Detection (Graph Demo)** | Financial Crime Intelligence / RegTech | NFPC Research / Local Workstation |

| Team Member | Responsibility |
| --- | --- |
| **Rohan Chaudhari** | Backend, API, Database & Integration |
| **Durvesh Suryawanshi** | Frontend, UI Dashboard & Integration |

| Top-240 Mules Captured | Precision | Recall | Pooled PR-AUC | Rules Baseline Top-240 |
| ---: | ---: | ---: | ---: | ---: |
| **160 / 240** | **66.67%** | **60.84%** | **0.5901** | 11 / 240 |

[Overview](#1-project-overview) · [Judge Tour](#judge-quick-tour-2-minutes) · [Results](#results-at-a-glance) · [Architecture](#5-system-architecture) · [ML Methodology](#8-machine-learning-methodology) · [Graph Intelligence](#9-graph-intelligence) · [Investigation](#10-investigation-and-explainability) · [Setup](#14-installation-and-local-setup) · [Limitations](#17-limitations-and-research-disclosures)

</div>

> **Judge quick read:** On 24,023 labelled training accounts with only 263 mule-labelled accounts, MULEGUARD AI captures **160 mules within a fixed review queue of 240 accounts** in pooled out-of-fold evaluation. We also tested whether graph reranking improves that queue. It does not: every tested graph displacement reduces capture. Graph intelligence is therefore used honestly for corroboration, relationship exploration and investigation context.

> **Research scope:** MULEGUARD AI is an investigation-support prototype validated retrospectively on the National Fraud Prevention Challenge (NFPC) Phase 1 dataset. It runs as a single-user local workstation application. It is not a production banking deployment, a live cross-bank integration or a regulatory compliance system. Model outputs are uncalibrated ranking scores, not probabilities of guilt and not automated enforcement triggers.

## Results at a glance

Evaluated on **24,023 labelled training accounts**, including **263 mule-labelled accounts (1.095%)**, using pooled out-of-fold predictions from 5-fold grouped cross-validation.

| Measure | Result | Interpretation |
| --- | ---: | --- |
| Transactions processed | 7,424,845 | NFPC Phase 1 transaction population |
| Accounts / counterparties | 40,038 / 101,837 | Account and counterparty universe |
| HGB-114 pooled ROC-AUC | 0.8991 | Retrospective ranking performance |
| HGB-114 pooled PR-AUC | 0.5901 | Against a 1.095% positive base rate |
| Top 240 review queue | 160 mules captured | 66.67% precision, 60.84% recall |
| Rules baseline Top 240 | 11 mules captured | Fixed-threshold heuristic comparison |
| Graph-only increment | 2 additional mules | Graph is used for corroboration, not detection replacement |

The central finding is deliberately two-sided: supervised ML provides strong retrospective prioritisation, while current graph reranking does **not** improve fixed-budget detection. Graph intelligence is therefore positioned for relationship exploration, corroboration and investigation context.


## Judge quick tour (2 minutes)

| Time | Open this | What it proves |
| --- | --- | --- |
| 0:00 to 0:20 | Overview and Start Here tour | Problem, dataset scale, operating mode and workflow |
| 0:20 to 0:50 | Detection Centre benchmark comparison | Dummy, rules, Logistic Regression, HGB and no-balances ablation under identical grouped folds |
| 0:50 to 1:20 | Suspicious Accounts, then `ACCT_044172` | Ranked queue, monthly activity, behavioural evidence, peer context, notes and case history |
| 1:20 to 1:45 | Network Explorer and `COMP_00001` | Bipartite account-counterparty relationships, shared counterparties and bounded graph exploration |
| 1:45 to 2:00 | Investigation Reports | Markdown, JSON and formula-safe CSV dossier export with activity history |

### Why this submission is different

- **Operational metric first:** performance is reported at fixed investigator review capacities, not only as ROC-AUC.
- **Credible baselines:** dummy, fixed rules, Logistic Regression, HGB and a balance-feature ablation use identical grouped folds.
- **Negative graph result published:** graph reranking is shown to reduce fixed-budget capture, so graph value is claimed only where evidence supports it.
- **Evidence discipline:** measured facts, computed indicators, model outputs and analyst interpretations are separated.
- **No guilt by score:** ranking supports investigation; it never declares an account holder guilty.

---

## Table of contents

0. [Judge quick tour](#judge-quick-tour-2-minutes)
1. [Project overview](#1-project-overview)
2. [Problem statement](#2-problem-statement)
3. [Proposed solution](#3-proposed-solution)
4. [Key features](#4-key-features)
5. [System architecture](#5-system-architecture)
6. [Technical workflow](#6-technical-workflow)
7. [Dataset and data engineering](#7-dataset-and-data-engineering)
8. [Machine learning methodology](#8-machine-learning-methodology)
9. [Graph intelligence](#9-graph-intelligence)
10. [Investigation and explainability](#10-investigation-and-explainability)
11. [Technology stack](#11-technology-stack)
12. [Project structure](#12-project-structure)
13. [Implementation status](#13-implementation-status)
14. [Installation and local setup](#14-installation-and-local-setup)
15. [API documentation](#15-api-documentation)
16. [Testing and validation](#16-testing-and-validation)
17. [Limitations and research disclosures](#17-limitations-and-research-disclosures)
18. [Future roadmap](#18-future-roadmap)
19. [Market and business potential](#19-market-and-business-potential)
20. [Team](#20-team)
21. [Acknowledgements and disclaimer](#21-acknowledgements-and-disclaimer)
22. [Final project summary](#22-final-project-summary)
23. [Appendix A: Detailed graph similarity results](#appendix-a-detailed-graph-similarity-results)
24. [Appendix B: Metric and evaluation definitions](#appendix-b-metric-and-evaluation-definitions)

---

## 1. Project overview

MULEGUARD AI helps investigators prioritise accounts that may be involved in money-mule activity, understand the behavioural and relationship evidence behind that prioritisation, and document an investigation in a structured case record.

Financial crime investigation is difficult because suspicious behaviour is rare, transaction volumes are large, and relevant activity may be distributed across accounts and counterparties. Reviewing accounts in isolation can miss shared-counterparty structure, while simple volume rules can disproportionately flag legitimate high-throughput accounts.

The platform therefore combines four capabilities:

- **Account prioritisation:** machine learning ranks accounts for a limited investigator review capacity.
- **Behavioural analysis:** account features and peer comparisons explain the signals contributing to a ranking.
- **Relationship exploration:** a bipartite account-counterparty graph shows shared counterparties and connected accounts.
- **Evidence-led investigation:** measured facts, computed indicators, model outputs and analyst interpretations are kept distinguishable.

A high ranking is a reason to investigate. It is not proof of financial crime.

## 2. Problem statement

Money-mule activity represented only **263 of 24,023 labelled training accounts (1.095%)** in the evaluated NFPC population. Investigators must find a small number of relevant accounts within a much larger population without treating every unusual transaction as evidence of wrongdoing.

The specific challenges addressed are:

- **Scale:** millions of transactions cannot be reviewed manually account by account.
- **Rarity:** conventional accuracy is misleading when positive cases represent approximately 1% of the population.
- **Coordination:** related accounts may share counterparties even when no direct account-to-account transfer is observed.
- **False positives:** legitimate businesses and high-throughput customers can resemble mule accounts on isolated volume measures.
- **Explainability:** investigators need traceable evidence, not only a model score.
- **Review capacity:** a useful system must perform well within the number of accounts analysts can actually inspect.

MULEGUARD AI does not claim that traditional anti-money-laundering (AML) controls are ineffective. It addresses the narrower problem of retrospective account prioritisation and evidence organisation for mule-account investigation.

## 3. Proposed solution

| Stage | Purpose | Main output |
| --- | --- | --- |
| **DETECT** | Machine learning ranks accounts for investigation | Prioritised review queue |
| **ANALYZE** | Behavioural features, peer context and risk indicators explain ranking signals | Account-level analytical evidence |
| **CONNECT** | Graph intelligence explores account-counterparty relationships | Shared counterparties, components and paths |
| **INVESTIGATE** | Structured evidence supports analyst review and case documentation | Account dossier, notes, status and activity history |
| **REPORT** | Findings are exported for review and record keeping | Markdown, JSON and formula-safe CSV dossiers |

The stages are connected but not interchangeable. ML is responsible for ranking. Graph analysis is responsible for relationship context. The investigation layer is responsible for human judgement and documentation.

## 4. Key features

### A. Data engineering

- DuckDB out-of-core analytical processing with a documented 1 GB memory cap and 2 threads.
- Parquet storage for transactions and account features.
- Separation of 36,527 reversal transactions.
- Preservation of 433 zero-transaction accounts.
- Account feature table containing 40,038 accounts and 118 columns.
- Separation of training out-of-fold scores (`cv_oof`) from unlabelled test predictions (`frozen_baseline_v1`).

### B. Machine learning

- Dummy Stratified baseline.
- Fixed-threshold rules heuristic using three domain signals.
- Logistic Regression with 114 features.
- HistGradientBoosting (HGB) with all 114 features.
- HGB ablation excluding balance features, using 108 features.
- Identical 5-fold `StratifiedGroupKFold(customer_id)` splits with seed 42.
- Pooled out-of-fold evaluation.
- Review-capacity analysis at Top 50, 100, 240 and 500.
- Customer-clustered bootstrap confidence intervals based on fixed pooled out-of-fold predictions.

### C. Graph intelligence

- Bipartite account-to-counterparty graph: `ACCT_* <-> CP_*`.
- Counterparty IDs are never treated as bank accounts.
- Shared-counterparty account similarity using shared count, Jaccard, Adamic-Adar and resource allocation.
- Connected-component and cluster exploration.
- Bounded Cytoscape subgraphs of up to 250 nodes.
- Four-hop bipartite path exploration.
- ML-versus-graph overlap analysis.
- Fixed-budget graph reranking experiment.

### D. Investigation intelligence

- Suspicious-account search and filtering across separate score populations.
- Account investigation view with monthly activity.
- Behavioural patterns and Leave-One-Account-Out (LOAO) robust peer comparison using median and median absolute deviation.
- Pass-through proximity and holding-gap analysis.
- Temporal co-activity and cluster-risk analysis.
- Provenance and grouped feature-occlusion analysis.
- Separation of measured evidence from analyst interpretation.
- Case status, analyst notes and SQLite investigation activity history.

### E. Reporting

- Markdown investigation report export.
- JSON dossier export.
- Formula-safe CSV dossier export.
- Case activity events including status updates, analyst notes and report exports.

### F. User interface

- React 18 and TypeScript investigation workbench built with Vite 6.
- Overview and platform guide with an 8-step judge walkthrough.
- Detection Centre with model inference, ROC and precision-recall curves, and benchmark comparison.
- Suspicious Accounts and Account Investigation views.
- Flow and Evidence Lab with Sankey aggregate flows and 7x24 activity heatmaps.
- Network Explorer and Coordinated Networks views.
- Investigation Reports view.

## 5. System architecture

```mermaid
flowchart TD
    A["NFPC transaction data<br/>Private artifacts outside Git"]
    B["Data processing<br/>Python and DuckDB"]
    C["Feature engineering<br/>Parquet account features"]
    D["Intelligence engine<br/>ML ranking, graph, patterns, evidence"]
    E["FastAPI backend<br/>SQLite case and activity store"]
    F["React and TypeScript frontend<br/>Investigation workbench"]
    G["Investigation and reporting<br/>Dossier, notes, history, exports"]

    A --> B --> C --> D --> E --> F --> G

    classDef navy fill:#0B1F3A,stroke:#0B1F3A,color:#FFFFFF;
    classDef blue fill:#DCE8F5,stroke:#4A6FA5,color:#0B1F3A;
    classDef grey fill:#EEF1F5,stroke:#8A97A8,color:#0B1F3A;
    class A,G navy;
    class B,C,D blue;
    class E,F grey;
```

| Layer | Responsibility |
| --- | --- |
| Data sources | NFPC Phase 1 transactions, accounts, counterparties and training labels held outside Git |
| Data processing | DuckDB analytical processing, transaction preparation and reversal separation |
| Feature engineering | Account-level behavioural, balance, counterparty, peer and network features stored in Parquet |
| Intelligence engine | ML ranking, bipartite graph analysis, flow proximity, behavioural patterns, cluster risk and grouped occlusion |
| Backend | FastAPI application services and SQLite case/activity persistence |
| Frontend | React and TypeScript workbench for detection, investigation, network exploration and reporting |
| Reporting | Markdown, JSON and formula-safe CSV investigation dossiers |

## 6. Technical workflow

```mermaid
flowchart LR
    A["Financial transactions"] --> B["Data processing"]
    B --> C["Feature engineering"]
    C --> D["ML ranking"]
    C --> E["Graph exploration"]
    D --> F["Structured evidence analysis"]
    E --> F
    F --> G["Account investigation"]
    G --> H["Report generation"]

    classDef navy fill:#0B1F3A,stroke:#0B1F3A,color:#FFFFFF;
    classDef blue fill:#DCE8F5,stroke:#4A6FA5,color:#0B1F3A;
    class A,H navy;
    class B,C,D,E,F,G blue;
```

ML ranking and graph exploration start from the same engineered account and counterparty data, but they answer different questions:

- **ML ranking:** Which accounts should investigators review first?
- **Graph exploration:** Which accounts and counterparties are related, and does that relationship corroborate or contextualise the ranking?

## 7. Dataset and data engineering

The project was developed and evaluated using the **National Fraud Prevention Challenge (NFPC) Phase 1** research dataset.

| Dataset measure | Count |
| --- | ---: |
| Transactions | 7,424,845 |
| Accounts | 40,038 |
| Counterparties | 101,837 |
| Labelled training accounts | 24,023 |
| Mule-labelled training accounts | 263 |
| Positive prevalence in training population | 1.095% |
| Unlabelled test accounts excluded from benchmark metrics | 16,015 |

### Processing pipeline

1. Raw NFPC files are treated as read-only and kept outside Git.
2. DuckDB performs out-of-core analytical processing.
3. Transactions are stored as ZSTD-compressed Parquet.
4. Reversal transactions are separated rather than silently merged into ordinary activity.
5. Account features are generated for all 40,038 accounts, including 433 zero-transaction accounts.
6. The resulting account feature table contains 118 columns.
7. Model evaluation uses 114 features, or 108 features in the no-balances ablation.

Private dataset files, generated Parquet artifacts and frozen model files are not distributed through this repository. Local paths are configured through environment variables described in the setup section.

## 8. Machine learning methodology

### Evaluation design

- **Population:** 24,023 labelled training accounts.
- **Positive class:** 263 mule-labelled accounts.
- **Validation:** 5-fold `StratifiedGroupKFold` grouped by `customer_id`.
- **Seed:** 42.
- **Primary pooled evaluation:** all out-of-fold predictions concatenated across folds.
- **Operational evaluation:** precision, recall and lift within fixed review capacities.
- **Excluded population:** 16,015 unlabelled test accounts are not used in benchmark metrics.

These are **retrospective grouped cross-validation results**, not prospective deployment results.

### Benchmark comparison

| Model | Fold ROC-AUC | Fold PR-AUC | Pooled ROC-AUC | Pooled PR-AUC | Top-240 mules |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy Stratified | 0.4967 | 0.0110 | 0.4967 | 0.0109 | 1 |
| Rules Heuristic | 0.8017 | 0.0613 | 0.8021 | 0.0584 | 11 |
| Logistic Regression (114) | 0.8827 | 0.4066 | 0.8814 | 0.3900 | 113 |
| **HGB All Features (114)** | **0.9001** | 0.5954 | **0.8991** | **0.5901** | **160** |
| HGB No Balances (108) | 0.8943 | **0.5956** | 0.8933 | **0.5901** | 159 |

Fold values are means across the five validation folds. Pooled values are calculated across all 24,023 concatenated out-of-fold predictions.

### Review-capacity analysis: HGB-114

| Review capacity | Mules captured | Precision | Recall of 263 |
| ---: | ---: | ---: | ---: |
| Top 50 | 44 | 88.00% | 16.73% |
| Top 100 | 80 | 80.00% | 30.42% |
| Top 240 | 160 | 66.67% | 60.84% |
| Top 500 | 192 | 38.40% | 73.00% |

This table is more operationally meaningful than accuracy because it reflects a fixed investigator workload.

### Bootstrap confidence intervals

Customer-clustered bootstrap intervals were calculated with 1,000 resamples across 24,005 `customer_id` clusters.

| Model | ROC-AUC 95% CI | PR-AUC 95% CI |
| --- | ---: | ---: |
| HGB-114 | 0.8716 to 0.9263 | 0.5306 to 0.6487 |
| HGB-108, no balances | 0.8656 to 0.9219 | 0.5282 to 0.6509 |

These intervals describe evaluation uncertainty on fixed pooled out-of-fold predictions. They do not capture variance from retraining the model on new samples.

### Interpretation

- HGB substantially outperforms dummy, rules and logistic-regression baselines on PR-AUC and Top-240 capture.
- Removing balance features barely changes pooled PR-AUC or Top-240 capture, suggesting that performance is not dependent on balance fields alone.
- The result does not prove prospective performance, causal understanding or freedom from temporal leakage.
- Scores remain uncalibrated ranking signals.

## 9. Graph intelligence

### Graph model

MULEGUARD AI models relationships as a bipartite graph:

```text
Account (ACCT_*) <-> Counterparty (CP_*) <-> Account (ACCT_*)
```

Two accounts are similar when they share counterparties. The project compares shared-counterparty count, Jaccard similarity, Adamic-Adar and resource allocation. Counterparties are not misrepresented as bank accounts, and a shared counterparty does not prove that funds moved directly between the connected accounts.

### ML-versus-graph overlap

Both lists contain 240 accounts drawn from the same 24,023 labelled training accounts.

| Segment | Accounts | Mule-labelled accounts | Precision |
| --- | ---: | ---: | ---: |
| ML Top 240 | 240 | 160 | 66.67% |
| Graph Top 240, Adamic-Adar | 240 | 35 | 14.58% |
| In both lists | 39 | 33 | 84.62% |
| ML only | 201 | 127 | 63.18% |
| Graph only | 201 | 2 | 1.00% |
| Combined unique union | 441 | 162 | 36.73% |

The overlap is useful corroboration: accounts ranked highly by both methods have high observed mule density. However, reviewing 201 additional graph-only accounts captures only 2 additional mules.

### Fixed-budget graph reranking experiment

| Queue strategy | Review budget | Mules captured | Change from ML-only |
| --- | ---: | ---: | ---: |
| ML Top 240 | 240 | 160 | 0 |
| ML Top 200 + Graph 40 | 240 | 145 | -15 |
| ML Top 190 + Graph 50 | 240 | 143 | -17 |
| ML Top 150 + Graph 90 | 240 | 127 | -33 |

**Finding:** current graph reranking does not improve fixed-budget ML detection. Displacing ML queue slots with graph-only candidates reduces capture at every tested split.

Graph intelligence is therefore used for:

- Relationship exploration.
- Corroboration of highly ranked accounts.
- Cluster and component context.
- Investigation path discovery.

It is not presented as an independent replacement for supervised ML ranking.

## 10. Investigation and explainability

The account investigation workflow brings together:

- Model ranking context and score population.
- Monthly account activity.
- Behavioural and peer-comparison indicators.
- Flow proximity and holding-gap analysis.
- Counterparty and network relationships.
- Grouped feature-occlusion deltas.
- Evidence provenance.
- Case status and analyst notes.
- SQLite investigation activity history.
- Markdown, JSON and CSV report exports.

### Evidence discipline

| Evidence type | Meaning |
| --- | --- |
| Measured fact | Directly observed account or transaction attribute |
| Computed indicator | Derived behavioural, peer, flow or network measure |
| Model output | Uncalibrated ranking signal from a specified model and score population |
| Analyst interpretation | Human conclusion recorded during investigation |

Keeping these categories separate reduces the risk that a model score is mistaken for observed evidence. Temporal proximity also does not prove that identical funds moved between counterparties.

<!-- SCREENSHOTS: Add genuine local-demo captures under docs/assets/ and uncomment.
### Application screenshots

#### Overview
![MULEGUARD AI overview](docs/assets/overview.png)

#### Benchmark comparison
![Benchmark comparison](docs/assets/benchmark-comparison.png)

#### Account investigation dossier
![Account investigation dossier](docs/assets/account-dossier.png)

#### Graph exploration
![Graph exploration](docs/assets/graph-exploration.png)
-->

## 11. Technology stack

| Technology | Purpose | Implementation area |
| --- | --- | --- |
| Python 3.12 | Data engineering, ML and backend services | `src/aml/`, `backend/`, `scripts/` |
| DuckDB 2.0 | Out-of-core analytical processing | NFPC ETL and feature generation |
| Parquet | Columnar transaction and feature storage | Generated data artifacts outside Git |
| Pandas and NumPy | Data manipulation and numerical processing | Feature and intelligence pipelines |
| SciPy | Scientific and statistical computation | Analysis components |
| scikit-learn | Logistic Regression, HGB and cross-validation | ML benchmarking |
| NetworkX | Graph and network analysis | Counterparty intelligence |
| Joblib | Frozen model artifact handling | Local model artifacts |
| FastAPI and Uvicorn | Backend API and local server | `backend/` |
| Pydantic | API data validation | Backend schemas |
| SQLite | Case status, notes and activity history | Local investigation store |
| React 18 | Investigation workbench | `frontend/` |
| TypeScript | Type-safe frontend development | `frontend/` |
| Vite 6 | Frontend development and production build | `frontend/` |
| Tailwind CSS 4 | Interface styling | `frontend/` |
| Recharts | Analytical charts | Benchmark and account views |
| Cytoscape.js | Interactive graph visualisation | Network exploration |
| Vitest | Frontend testing | `frontend/` |

## 12. Project structure

```text
DECODEP_Hackthon2026/
├── .github/workflows/       # Continuous integration workflows
├── backend/                 # FastAPI backend and investigation services
│   ├── main.py              # Backend application entry point
│   ├── intelligence.py      # Intelligence API functionality
│   └── explain_v2.py        # Provenance and grouped occlusion
├── data/aml/                # AML data-related project files
├── docs/                    # Project documentation
├── frontend/                # React, TypeScript and Vite workbench
├── scripts/                 # Training, validation and benchmark scripts
│   ├── train_nfpc_model.py
│   ├── validate_phase5_intelligence.py
│   └── benchmark_counterparty_similarity.py
├── sql/                     # SQL assets
├── src/aml/                 # Core data, feature and intelligence modules
│   ├── nfpc_data.py
│   ├── nfpc_features.py
│   ├── nfpc_network.py
│   ├── nfpc_flow.py
│   ├── nfpc_patterns.py
│   └── nfpc_cluster_risk.py
├── tests/                   # Backend and project tests
├── Makefile
├── pyproject.toml
├── run_demo.py
├── run_model.py
└── README.md
```

Private NFPC source data, generated Parquet files and frozen model artifacts are stored outside the repository.

## 13. Implementation status

| Status | Capability |
| --- | --- |
| Implemented | DuckDB and Parquet data pipeline, feature engineering, five-model benchmark, grouped cross-validation, pooled OOF evaluation, review-capacity analysis, clustered bootstrap intervals |
| Implemented | Bipartite counterparty graph, four similarity methods, ML-graph overlap analysis, fixed-budget reranking experiment |
| Implemented | React investigation workbench, benchmark comparison, account investigation, network exploration, case notes/status/history and report exports |
| Implemented with methodological limits | Retrospective ML ranking, transductive graph features, uncalibrated scores, LOAO peer comparison with high branch fallback |
| Not implemented | Prospective temporal validation, calibrated probabilities, authentication, RBAC, TLS, immutable audit log, streaming detection, production deployment |

Future capabilities listed in the roadmap are proposals, not current functionality.

## 14. Installation and local setup

### Prerequisites

- Python 3.12
- Node.js and npm
- Git
- Authorised local access to the NFPC dataset and generated MULEGUARD artifacts for the full demo

The verification suites can be run without the external NFPC data. The full investigation demo requires the private local data artifacts.

### Clone the repository

```bash
git clone https://github.com/Rohan1507-rc/DECODEP_Hackthon2026.git
cd DECODEP_Hackthon2026
```

### Backend setup: Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[api,dev]"
```

### Backend setup: Linux or macOS

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[api,dev]"
```

### Configure local data paths

Set these variables when the dataset and generated artifacts are not in the default local locations.

Windows PowerShell:

```powershell
$env:MULEGUARD_DATA_DIR = "C:\path\to\muleguard-data"
$env:MULEGUARD_RAW_DIR = "C:\path\to\nfpc-raw-data"
```

Linux or macOS:

```bash
export MULEGUARD_DATA_DIR="/path/to/muleguard-data"
export MULEGUARD_RAW_DIR="/path/to/nfpc-raw-data"
```

Do not commit dataset files, model artifacts, credentials or local environment files.

### Frontend setup

```bash
cd frontend
npm install
cd ..
```

### Run the application

Start the backend in one terminal:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Start the frontend in a second terminal:

```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`, select **Start Here (Tour)**, and inspect the documented example account `ACCT_044172` and component `COMP_00001` when using the full local dataset.

## 15. API documentation

The backend is a FastAPI application started from `backend.main:app`. Its functional areas support:

- Platform overview and operating-mode information.
- Detection and benchmark comparison.
- Suspicious-account and account-investigation data.
- Flow, evidence and network exploration.
- Case status, analyst notes and activity history.
- Investigation report export.

When the backend is running locally, use the generated OpenAPI documentation provided by the local FastAPI application to inspect the exact routes, request schemas and response schemas for the checked-out version.

<!-- API ROUTES: Replace this comment with a verified endpoint table generated from the running OpenAPI schema. Do not publish routes copied from an older build. -->

## 16. Testing and validation

Run backend and repository checks from the project root:

```bash
ruff check .
python -m compileall -q src tests scripts backend
pytest -q
```

Run frontend checks:

```bash
cd frontend
npm run typecheck
npm run test
npm run build
```

Offline benchmark and validation entry points include:

```bash
python scripts/train_nfpc_model.py
python scripts/validate_phase5_intelligence.py
python scripts/benchmark_counterparty_similarity.py
```

Benchmark scripts that use real NFPC data require authorised local dataset access and the configured data directories.

## 17. Limitations and research disclosures

1. **Retrospective evaluation:** Metrics reflect historical NFPC training accounts from 2020 to 2025. Prospective deployment performance is unverified.
2. **No temporal validation:** The local labels do not include `suspicious_start` or `suspicious_end`, so temporal overlap and early-detection performance cannot be evaluated locally.
3. **Transductive graph features:** `shared_cp_cnt` and `two_hop_peer_acct_cnt` were computed across all 40,038 accounts. Labels were not used, but test-account counterparties were visible before cross-validation splitting.
4. **Uncalibrated scores:** Outputs are class-weighted ranking scores, not calibrated probabilities or proof of criminal activity.
5. **Peer-group fallback:** 39,807 of 40,038 accounts, or 99.42%, fall back from exact branch code to a broader currency, rural-branch and product-family peer group.
6. **Private-data reproducibility:** The NFPC dataset, generated Parquet artifacts and frozen models are outside Git, limiting full external reproduction.
7. **Localhost-only operation:** The application is a single-user research workstation system without authentication, RBAC or TLS.
8. **Mutable case history:** SQLite `case_events` records local investigation activity but is not a cryptographic or immutable audit log.
9. **Graph limitation:** Current graph reranking reduces fixed-budget mule capture and is used only for corroboration and context.
10. **Fund-tracing limitation:** Temporal proximity in a single-entry ledger does not prove that identical funds moved between counterparties.

MULEGUARD AI is a research and investigation-support prototype. It is not a production banking AML system.

## 18. Future roadmap

The following are proposed future developments, not implemented functionality:

- Prospective and rolling-origin temporal validation.
- Prediction-date feature snapshots to reduce temporal leakage risk.
- Model calibration and uncertainty-aware review queues.
- Improved graph methods evaluated under fixed review budgets.
- Stronger counter-evidence and missing-evidence analysis.
- Secure multi-user investigation with authentication and RBAC.
- Tamper-evident audit controls.
- Scalable database and deployment infrastructure.
- Institutional data and case-management integrations.
- Streaming transaction intelligence.

## 19. Market and business potential

Potential institutional users include:

- Banks.
- Non-banking financial companies (NBFCs).
- Fintech companies.
- Payment providers.
- Compliance technology providers.

Potential commercial models include enterprise licensing, software-as-a-service subscriptions, API-based intelligence services and custom institutional deployments.

No customers, partnerships, revenue or market-size claims are made for the current research prototype.

## 20. Team

| Team Member | Responsibility |
| --- | --- |
| **Rohan Chaudhari** | Backend, API, Database & Integration |
| **Durvesh Suryawanshi** | Frontend, UI Dashboard & Integration |

**Hackathon:** HACKDAY 2.0

**Problem ID:** FIN06: Cross-Bank Mule Network Detection (Graph Demo)

**Project:** MULEGUARD AI

## 21. Acknowledgements and disclaimer

This project uses the National Fraud Prevention Challenge (NFPC) Phase 1 research dataset for retrospective development and evaluation.

MULEGUARD AI supports human investigation. Its rankings and indicators do not establish that an account holder committed financial crime. Any operational decision requires independent evidence, institutional review and applicable legal and regulatory processes.

## 22. Final project summary

**MULEGUARD AI transforms complex financial transaction data into transparent, explainable and actionable investigation intelligence.**

`DETECT → ANALYZE → CONNECT → INVESTIGATE → REPORT`

Its contribution is not a claim that one model or graph algorithm solves financial crime. Its contribution is a measured investigation workflow: prioritise accounts under a fixed review capacity, inspect behavioural and relationship evidence, test whether graph methods actually help, disclose where they do not, and preserve a structured record for human judgement.

---

## Appendix A: Detailed graph similarity results

All similarity methods were evaluated on the same bipartite shared-counterparty universe. Denominators use labelled training accounts only, and recall is measured against all 263 mule-labelled training accounts.

- `min_shared_cp=2`: 5,693 edges, 959 components and 3,648 covered training accounts.
- `min_shared_cp=3`: 90 edges, 51 components and 41 covered training accounts.

| Tier and metric | Top 20 clusters | Top 100 accounts | Top 240 accounts |
| --- | ---: | ---: | ---: |
| `min_shared_cp=3`, shared count | 15/35, 42.9% precision | 20/41, 48.8% precision | 20/41, 48.8% precision |
| `min_shared_cp=3`, Jaccard | 16/36, 44.4% precision | 20/41, 48.8% precision | 20/41, 48.8% precision |
| `min_shared_cp=3`, Adamic-Adar | 16/32, 50.0% precision | 20/41, 48.8% precision | 20/41, 48.8% precision |
| `min_shared_cp=3`, resource allocation | 16/32, 50.0% precision | 20/41, 48.8% precision | 20/41, 48.8% precision |
| `min_shared_cp=2`, shared count | 116/2,393, 4.8% precision | 20/100, 20.0% precision | 26/240, 10.8% precision |
| `min_shared_cp=2`, Jaccard | 1/17, 5.9% precision | 14/100, 14.0% precision | 14/240, 5.8% precision |
| `min_shared_cp=2`, Adamic-Adar | 4/25, 16.0% precision | 23/100, 23.0% precision | 35/240, 14.6% precision |
| `min_shared_cp=2`, resource allocation | 4/25, 16.0% precision | 23/100, 23.0% precision | 31/240, 12.9% precision |

Only 41 training accounts exist in the `min_shared_cp >= 3` backbone. Small differences at that tier do not establish statistical superiority between similarity weightings.

## Appendix B: Metric and evaluation definitions

### Fold mean

The average metric across five validation folds. Each fold contains approximately 4,805 accounts and 53 mule-labelled accounts.

### Pooled out-of-fold evaluation

Out-of-fold predictions from all five folds are concatenated across the 24,023 labelled training accounts. Pooled Top 240 means the 240 highest-ranked accounts in that combined population.

### Precision, recall and lift

- **Precision:** mule-labelled accounts divided by accounts reviewed.
- **Recall:** mule-labelled accounts captured divided by all 263 mule-labelled training accounts.
- **Lift:** observed precision divided by the 1.095% training-population base rate.

### Rules heuristic

The rules baseline uses fixed, unfitted domain thresholds: 60 counterparties, 0.25 near-50k share and 10 pass-through events. It produces 7,891 distinct scores across 24,023 accounts. Ties are resolved deterministically by descending score and then account ID.

### Score populations

- `cv_oof`: out-of-fold scores for labelled training accounts, used for retrospective benchmark evaluation.
- `frozen_baseline_v1`: predictions for unlabelled accounts from the frozen baseline model, excluded from labelled benchmark metrics.
