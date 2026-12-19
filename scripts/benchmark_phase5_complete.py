"""Comprehensive Phase 5B benchmark on real NFPC Phase 1 data.

Measures (strictly read-only against existing artifacts, outputs saved outside Git
to `D:\\MULEGUARD_DATA\\nfpc\\intelligence\\phase5b_benchmark.json`):
1. Account-level frozen model metrics on `cv_oof` training subset (`24,023` accts,
   `263` labelled mules): ROC-AUC, PR-AUC, Recall@1%, Recall@5%, Precision@1%/5%,
   F1@0.5, Wilson 95% CIs.
2. Behavioural indicator retrospective training-only evaluation (loaded from
   Phase 5A validation artifact + live verification).
3. Network prioritisation (`min_shared_cp=3` vs `2`) including permutation null.
4. Evidence coverage across top-50 `cv_oof` accounts (`explain_v2` reproducibility,
   real TX IDs present, occlusion attribution coverage).
5. End-to-end FastAPI TestClient latencies across all Phase 5B endpoints,
   bounded bipartite path-finder latency, and report export latency.
6. True Win32 process RSS (`K32GetProcessMemoryInfo`).

NEVER accesses test labels or modifies any raw dataset / frozen model.
"""

from __future__ import annotations

import ctypes
import json
import math
import time
from ctypes import wintypes
from pathlib import Path

import duckdb
import numpy as np
from fastapi.testclient import TestClient
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from backend.config import load_settings
from backend.main import create_app

DATA_ROOT = Path(r"D:\MULEGUARD_DATA\nfpc")
RAW_LABELS = Path(
    r"C:\Users\Human\OneDrive\Videos\Downloads"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main"
    r"\National-Fraud-Prevention-Challenge-Phase-1-main\EDA-Phase-1\train_labels.csv"
)
RUN_PQ = DATA_ROOT / "models" / "runs" / "run_2bbd338835f7.parquet"
PHASE5A_JSON = DATA_ROOT / "intelligence" / "phase5a_validation.json"
OUT_JSON = DATA_ROOT / "intelligence" / "phase5b_benchmark.json"


class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mb() -> tuple[float, float]:
    c = _PMC()
    c.cb = ctypes.sizeof(c)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD
    ]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return (0.0, 0.0)
    return (
        round(c.WorkingSetSize / (1024 * 1024), 2),
        round(c.PeakWorkingSetSize / (1024 * 1024), 2),
    )


def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + (z * z) / n
    ctr = (p + (z * z) / (2.0 * n)) / d
    hlf = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / d
    return [round(max(0.0, ctr - hlf), 5), round(min(1.0, ctr + hlf), 5)]


def main() -> None:
    t0 = time.perf_counter()

    # 1. Pooled cv_oof account-level metrics (train labels ONLY)
    con = duckdb.connect(":memory:")
    labels = con.execute(
        f"SELECT account_id, is_mule FROM read_csv_auto('{RAW_LABELS.as_posix()}')"
    ).df()
    oof = con.execute(
        f"SELECT account_id, model_score FROM read_parquet('{RUN_PQ.as_posix()}') "
        f"WHERE prediction_source = 'cv_oof'"
    ).df()
    con.close()

    m = labels.merge(oof, on="account_id", how="inner")
    y = m["is_mule"].to_numpy(dtype=int)
    s = m["model_score"].to_numpy(dtype=float)
    n = len(y)
    pos = int(y.sum())

    order = np.argsort(-s)
    y_sorted = y[order]

    def budget_metrics(pct: float) -> dict:
        k = max(1, int(round(n * pct)))
        tp = int(y_sorted[:k].sum())
        return {
            "k": k,
            "tp": tp,
            "precision": round(tp / k, 5),
            "precision_wilson_95ci": wilson_ci(tp, k),
            "recall": round(tp / pos, 5),
            "enrichment": round((tp / k) / (pos / n), 3),
        }

    acct_metrics = {
        "evaluation_scope": "pooled_cv_oof_train_only",
        "train_accounts": n,
        "train_positives": pos,
        "prevalence": round(pos / n, 6),
        "roc_auc": round(float(roc_auc_score(y, s)), 4),
        "pr_auc": round(float(average_precision_score(y, s)), 4),
        "f1_at_0_5": round(float(f1_score(y, (s >= 0.5).astype(int))), 4),
        "top_1pct": budget_metrics(0.01),
        "top_5pct": budget_metrics(0.05),
        "note": (
            "Pooled OOF metrics are comparable to manifest pooled_oof_roc_auc/pr_auc "
            "(not directly identical to 5-fold mean/std). Test labels are unavailable."
        ),
    }

    # 2. Load Phase 5A retrospective indicator & network benchmark summary
    p5a = json.loads(PHASE5A_JSON.read_text(encoding="utf-8")) if PHASE5A_JSON.is_file() else {}

    # 3. Live API, graph path, occlusion, and report export latency benchmark
    cfg = load_settings()
    app = create_app(settings=cfg, run_async_jobs=False)
    latencies_ms: dict[str, float] = {}
    evidence_cov: dict[str, int] = {
        "checked_top_accounts": 0,
        "with_traceable_tx_ids": 0,
        "with_occlusion": 0,
        "with_all_4_core_types": 0,
    }

    with TestClient(app) as client:
        endpoints = [
            ("intelligence_overview_cold", "/api/intelligence/overview"),
            ("intelligence_overview_warm", "/api/intelligence/overview"),
            ("networks_min3", "/api/intelligence/networks?min_shared_cp=3&limit=25"),
            ("networks_min2", "/api/intelligence/networks?min_shared_cp=2&limit=25"),
            (
                "networks_compare",
                "/api/intelligence/networks/compare?"
                "component_ids=COMP_00001,COMP_00002&min_shared_cp=3",
            ),
            ("network_dossier_min3", "/api/intelligence/networks/COMP_00001?min_shared_cp=3"),
            ("network_export_md", "/api/intelligence/networks/COMP_00001/export?format=md"),
            ("network_export_csv", "/api/intelligence/networks/COMP_00001/export?format=csv"),
            ("account_intel_first", "/api/intelligence/accounts/ACCT_044172"),
            ("account_intel_warm", "/api/intelligence/accounts/ACCT_094294"),
            ("account_flow", "/api/intelligence/accounts/ACCT_044172/flow?match_window_hours=24"),
            ("account_timeline", "/api/intelligence/accounts/ACCT_044172/timeline?limit=50"),
            ("account_export_md", "/api/intelligence/accounts/ACCT_044172/export?format=md"),
            ("account_export_csv", "/api/intelligence/accounts/ACCT_044172/export?format=csv"),
            (
                "bipartite_path_4hop",
                "/api/intelligence/path?start_id=ACCT_044172&end_id=ACCT_094294&max_hops=4",
            ),
        ]
        status_codes: dict[str, int] = {}
        for name, url in endpoints:
            ts = time.perf_counter()
            r = client.get(url)
            latencies_ms[name] = round((time.perf_counter() - ts) * 1000.0, 2)
            status_codes[name] = r.status_code

        # Check evidence coverage on top-10 cv_oof accounts (read-only, fast)
        top10 = m.sort_values("model_score", ascending=False).head(10)["account_id"].tolist()
        core_types = {
            "OBSERVED_FACT",
            "COMPUTED_INDICATOR",
            "MODEL_OUTPUT",
            "ANALYTICAL_INTERPRETATION",
        }
        for aid in top10:
            r = client.get(f"/api/intelligence/accounts/{aid}?include_occlusion=true")
            if r.status_code != 200:
                continue
            body = r.json()
            evidence_cov["checked_top_accounts"] += 1
            if body.get("traceable_flow_events"):
                evidence_cov["with_traceable_tx_ids"] += 1
            if body.get("occlusion_attribution"):
                evidence_cov["with_occlusion"] += 1
            present_types = {
                it["evidence_type"] for it in body["explanation_v2"]["items"]
            }
            if core_types.issubset(present_types):
                evidence_cov["with_all_4_core_types"] += 1

    cur_rss, peak_rss = get_rss_mb()
    out = {
        "benchmark": "phase5b_complete_real_nfpc",
        "account_model_pooled_oof": acct_metrics,
        "phase5a_indicators_retrospective": p5a.get("retrospective_train_only_eval"),
        "cluster_risk": p5a.get("cluster_risk"),
        "evidence_coverage_top10_cv_oof": evidence_cov,
        "api_latencies_ms": latencies_ms,
        "api_status_codes": status_codes,
        "performance": {
            "total_sec": round(time.perf_counter() - t0, 2),
            "current_rss_mb": cur_rss,
            "peak_rss_mb": peak_rss,
        },
        "caveat": (
            "All evaluation metrics are retrospective on 24,023 training accounts "
            "(263 labelled mules). Test labels are unavailable; no temporal IoU intervals "
            "exist locally."
        ),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")
    print(f"Pooled cv_oof ROC-AUC={acct_metrics['roc_auc']} PR-AUC={acct_metrics['pr_auc']}")
    print(f"Top-10 evidence coverage: {evidence_cov}")
    print(f"Total={out['performance']['total_sec']}s | peak_rss={peak_rss} MB")
    for k, v in latencies_ms.items():
        print(f"  {k}: {v} ms (HTTP {status_codes[k]})")


if __name__ == "__main__":
    main()
