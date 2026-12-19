"""Coordinated Network Discovery engine for NFPC Phase 1 (Phase 5.1).

Operates strictly on the real bipartite ledger (`ACCOUNT <-> COUNTERPARTY`),
preserving `ACCT_*` and `CP_*` as distinct node types and never accessing
labels (`is_mule`, `train_labels`, `mule_flag_date`, `alert_reason`, etc.).

Key capabilities:
1. Sparse shared-counterparty backbone (`build_shared_cp_backbone`) — DuckDB
   out-of-core projection defaulting to `min_shared_cp >= 2` to avoid the dense
   1-shared-CP hairball (`1.50M` edges) while capturing high-signal co-sharing
   pairs (`5,693` edges on NFPC Phase 1).
2. Deterministic connected components (`find_connected_components`).
3. Multi-seed reproducible Louvain community detection (`detect_louvain_communities`)
   using built-in `networkx.community.louvain_communities`, reporting pairwise
   Adjusted Rand Index (ARI) stability and modularity.
4. Bounded shortest-path finder (`find_bounded_bipartite_paths`) strictly on the
   original bipartite `ACCOUNT <-> COUNTERPARTY` graph (`max_hops <= 4`).
5. Descriptive measured network statistics (`compute_network_stats`).

Reversal policy:
- By default (`exclude_reversals=False`), negative reversal transactions remain
  eligible to define an interaction edge between an account and a counterparty,
  because a reversed transfer still records contact between the two entities.
  Set `exclude_reversals=True` to restrict to positive non-reversal entries.

NOTE: Discovered components and communities are *coordinated-activity candidates*
for human investigation — NEVER confirmed criminal networks.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable

import duckdb
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

DEFAULT_MIN_SHARED_CP = 2
MAX_ALLOWED_HOPS = 4
DEFAULT_LOUVAIN_SEEDS: tuple[int, ...] = (7, 19, 42, 73, 99)

_ACCT_RE = re.compile(r"^ACCT_[A-Za-z0-9_]+$")
_CP_RE = re.compile(r"^CP_[A-Za-z0-9_]+$")


def _validate_node_id(node_id: str, node_type: str) -> str:
    value = str(node_id).strip()
    if node_type == "account":
        if not _ACCT_RE.match(value):
            raise ValueError(f"Invalid account identifier: {node_id!r}.")
    elif node_type == "counterparty":
        if not _CP_RE.match(value):
            raise ValueError(f"Invalid counterparty identifier: {node_id!r}.")
    else:
        raise ValueError(
            f"Invalid node_type: {node_type!r} (expected 'account' or 'counterparty')."
        )
    return value


def _infer_node_type(node_id: str) -> str:
    value = str(node_id).strip()
    if _ACCT_RE.match(value):
        return "account"
    if _CP_RE.match(value):
        return "counterparty"
    raise ValueError(
        f"Identifier {node_id!r} must match ACCT_* or CP_* format."
    )


def _where_tx_sql(
    cutoff_ts: str | None,
    exclude_reversals: bool,
) -> str:
    clauses: list[str] = []
    if cutoff_ts is not None:
        ts_str = pd.Timestamp(cutoff_ts).strftime("%Y-%m-%d %H:%M:%S")
        clauses.append(f"transaction_timestamp <= TIMESTAMP '{ts_str}'")
    if exclude_reversals:
        clauses.append("NOT is_reversal")
    return ("WHERE " + " AND ".join(clauses)) if clauses else ""


def build_shared_cp_backbone(
    con: duckdb.DuckDBPyConnection,
    tx_source: str = "transactions",
    min_shared_cp: int = DEFAULT_MIN_SHARED_CP,
    max_cp_degree: int | None = None,
    cutoff_ts: str | None = None,
    exclude_reversals: bool = False,
    accounts_view: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the sparse shared-counterparty account-pair backbone in DuckDB.

    Args:
        con: DuckDB connection.
        tx_source: View/table name or `read_parquet(...)` expression with columns
            `account_id`, `counterparty_id`, `transaction_timestamp`, `is_reversal`.
        min_shared_cp: Minimum distinct shared counterparties required to keep an
            `(account_a, account_b)` edge (default `2`).
        max_cp_degree: Optional upper bound on counterparty degree to guard against
            super-hub explosion on future datasets (`None` = no cap).
        cutoff_ts: Optional inclusive upper timestamp filter for temporal causality.
        exclude_reversals: If `True`, ignore rows where `is_reversal` is true.
        accounts_view: Optional safe accounts view providing `(account_id, branch_code)`
            to attach a measured `same_branch` boolean flag (must NOT contain labels).

    Returns:
        `(edges_df, cp_map_df)`:
        - `edges_df`: one row per undirected pair `(account_a, account_b)` with
          `account_a < account_b`, `shared_cp_cnt`, `jaccard`, `adamic_adar`,
          and optional `same_branch`.
        - `cp_map_df`: distinct `(account_a, account_b, counterparty_id)` evidence
          links belonging to retained backbone edges (preserves bipartite provenance).
    """
    if min_shared_cp < 1:
        raise ValueError("min_shared_cp must be >= 1.")
    if max_cp_degree is not None and max_cp_degree < 2:
        raise ValueError("max_cp_degree must be >= 2 when provided.")

    where_sql = _where_tx_sql(cutoff_ts=cutoff_ts, exclude_reversals=exclude_reversals)

    # Guard against namespace collisions between account_id and counterparty_id.
    overlap = int(
        con.execute(
            f"""
            WITH bip AS (
                SELECT DISTINCT account_id, counterparty_id
                FROM {tx_source}
                {where_sql}
            )
            SELECT count(*)
            FROM (SELECT DISTINCT counterparty_id AS id FROM bip) c
            JOIN (SELECT DISTINCT account_id AS id FROM bip) a USING (id)
            """
        ).fetchone()[0]
    )
    if overlap > 0:
        raise ValueError(
            f"Namespace collision detected: {overlap} counterparty_id values match account_id."
        )

    cp_cap_sql = (
        f"HAVING count(*) >= 2 AND count(*) <= {int(max_cp_degree)}"
        if max_cp_degree is not None
        else "HAVING count(*) >= 2"
    )
    same_branch_select = (
        ", (aa.branch_code IS NOT NULL AND aa.branch_code = ab.branch_code) AS same_branch"
        if accounts_view
        else ""
    )
    same_branch_join = (
        f"LEFT JOIN {accounts_view} aa ON p.account_a = aa.account_id "
        f"LEFT JOIN {accounts_view} ab ON p.account_b = ab.account_id"
        if accounts_view
        else ""
    )

    edges_df = con.execute(
        f"""
        WITH bip AS (
            SELECT DISTINCT account_id, counterparty_id
            FROM {tx_source}
            {where_sql}
        ),
        acct_deg AS (
            SELECT account_id, count(*) AS a_deg FROM bip GROUP BY 1
        ),
        cp_deg AS (
            SELECT counterparty_id, count(*) AS c_deg
            FROM bip
            GROUP BY 1
            {cp_cap_sql}
        ),
        pairs AS (
            SELECT
                a.account_id AS account_a,
                b.account_id AS account_b,
                count(*) AS shared_cp_cnt,
                sum(1.0 / ln(c.c_deg::DOUBLE)) AS adamic_adar,
                sum(1.0 / c.c_deg::DOUBLE) AS resource_allocation
            FROM bip a
            JOIN cp_deg c ON a.counterparty_id = c.counterparty_id
            JOIN bip b ON a.counterparty_id = b.counterparty_id
                AND a.account_id < b.account_id
            GROUP BY 1, 2
            HAVING count(*) >= {int(min_shared_cp)}
        )
        SELECT
            p.account_a,
            p.account_b,
            p.shared_cp_cnt,
            p.shared_cp_cnt::DOUBLE
                / nullif((da.a_deg + db.a_deg - p.shared_cp_cnt), 0) AS jaccard,
            p.adamic_adar,
            p.resource_allocation
            {same_branch_select}
        FROM pairs p
        JOIN acct_deg da ON p.account_a = da.account_id
        JOIN acct_deg db ON p.account_b = db.account_id
        {same_branch_join}
        ORDER BY p.shared_cp_cnt DESC, p.adamic_adar DESC, p.account_a ASC, p.account_b ASC
        """
    ).df()

    if edges_df.empty:
        empty_cols = [
            "account_a",
            "account_b",
            "shared_cp_cnt",
            "jaccard",
            "adamic_adar",
            "resource_allocation",
        ]
        if accounts_view:
            empty_cols.append("same_branch")
        return (
            pd.DataFrame(columns=empty_cols),
            pd.DataFrame(columns=["account_a", "account_b", "counterparty_id"]),
        )

    # Register retained pairs to extract exact shared counterparty provenance cleanly.
    con.register("_retained_pairs", edges_df[["account_a", "account_b"]])
    try:
        cp_map_df = con.execute(
            f"""
            WITH bip AS (
                SELECT DISTINCT account_id, counterparty_id
                FROM {tx_source}
                {where_sql}
            )
            SELECT p.account_a, p.account_b, a.counterparty_id
            FROM _retained_pairs p
            JOIN bip a ON p.account_a = a.account_id
            JOIN bip b ON p.account_b = b.account_id
                AND a.counterparty_id = b.counterparty_id
            ORDER BY p.account_a, p.account_b, a.counterparty_id
            """
        ).df()
    finally:
        con.unregister("_retained_pairs")

    return edges_df, cp_map_df


def _backbone_to_nx(edges_df: pd.DataFrame, weight_col: str = "adamic_adar") -> nx.Graph:
    g = nx.Graph()
    for row in edges_df.itertuples(index=False):
        weight = float(getattr(row, weight_col))
        g.add_edge(
            str(row.account_a),
            str(row.account_b),
            weight=weight,
            shared_cp_cnt=int(row.shared_cp_cnt),
        )
    return g


def find_connected_components(
    edges_df: pd.DataFrame,
    cp_map_df: pd.DataFrame | None = None,
    all_accounts: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identify deterministic weakly connected components on the shared-CP backbone.

    Isolated accounts (when `all_accounts` is provided) receive `component_id = 'ISO_<id>'`
    or single-node component records so zero-edge accounts are never silently dropped.
    """
    g = _backbone_to_nx(edges_df) if not edges_df.empty else nx.Graph()
    if all_accounts is not None:
        for aid in sorted({str(a) for a in all_accounts}):
            g.add_node(aid)

    if g.number_of_nodes() == 0:
        return (
            pd.DataFrame(
                columns=[
                    "component_id",
                    "account_count",
                    "counterparty_count",
                    "edge_count",
                    "total_shared_cp_weight",
                    "density",
                    "is_isolated",
                ]
            ),
            pd.DataFrame(columns=["account_id", "component_id", "degree"]),
        )

    cp_by_acct: dict[str, set[str]] = {}
    if cp_map_df is not None and not cp_map_df.empty:
        for r in cp_map_df.itertuples(index=False):
            cp_by_acct.setdefault(str(r.account_a), set()).add(str(r.counterparty_id))
            cp_by_acct.setdefault(str(r.account_b), set()).add(str(r.counterparty_id))

    # Stable canonical ordering: largest account count, most edges, lex min account_id.
    raw_comps = list(nx.connected_components(g))
    decorated = []
    for nodes in raw_comps:
        sub = g.subgraph(nodes)
        min_node = min(nodes)
        decorated.append((len(nodes), sub.number_of_edges(), min_node, sorted(nodes), sub))
    decorated.sort(key=lambda t: (-t[0], -t[1], t[2]))

    comp_rows = []
    mem_rows = []
    multi_idx = 1
    for n_acct, n_edge, _min_node, nodes_sorted, sub in decorated:
        if n_acct == 1:
            cid = f"ISO_{nodes_sorted[0]}"
            is_iso = True
        else:
            cid = f"COMP_{multi_idx:05d}"
            multi_idx += 1
            is_iso = False

        shared_cps: set[str] = set()
        for aid in nodes_sorted:
            shared_cps.update(cp_by_acct.get(aid, ()))
        tot_weight = float(
            sum(d.get("shared_cp_cnt", 0) for _, _, d in sub.edges(data=True))
        )
        density = float(nx.density(sub)) if n_acct >= 2 else 0.0
        comp_rows.append({
            "component_id": cid,
            "account_count": int(n_acct),
            "counterparty_count": int(len(shared_cps)),
            "edge_count": int(n_edge),
            "total_shared_cp_weight": tot_weight,
            "density": density,
            "is_isolated": is_iso,
        })
        for aid in nodes_sorted:
            mem_rows.append({
                "account_id": aid,
                "component_id": cid,
                "degree": int(sub.degree(aid)),
            })

    return pd.DataFrame(comp_rows), pd.DataFrame(mem_rows)


def detect_louvain_communities(
    edges_df: pd.DataFrame,
    seeds: Iterable[int] = DEFAULT_LOUVAIN_SEEDS,
    weight_col: str = "adamic_adar",
    resolution: float = 1.0,
) -> dict:
    """Run seeded, reproducible Louvain community detection across multiple seeds.

    Returns primary-seed (first seed) community assignments alongside modularity,
    pairwise Adjusted Rand Index (ARI) stability across seeds, and community size
    distribution. Requires only built-in `networkx.community.louvain_communities`.
    """
    seed_list = list(seeds)
    if not seed_list:
        raise ValueError("At least one seed must be provided.")
    if resolution <= 0:
        raise ValueError("resolution must be positive.")

    if edges_df.empty:
        return {
            "memberships": pd.DataFrame(columns=["account_id", "community_id"]),
            "community_sizes": pd.DataFrame(columns=["community_id", "account_count"]),
            "seeds": seed_list,
            "primary_seed": seed_list[0],
            "modularity_by_seed": {},
            "community_count_by_seed": {},
            "pairwise_ari_mean": None,
            "pairwise_ari_min": None,
            "size_summary": {"count": 0, "min": 0, "median": 0.0, "p95": 0.0, "max": 0},
            "note": "Empty graph — no communities detected.",
        }

    g = _backbone_to_nx(edges_df, weight_col=weight_col)
    node_order = sorted(g.nodes())
    label_vectors: dict[int, list[int]] = {}
    mod_by_seed: dict[int, float] = {}
    cnt_by_seed: dict[int, int] = {}

    for sd in seed_list:
        comms = nx.community.louvain_communities(
            g, weight="weight", resolution=resolution, seed=int(sd)
        )
        # Canonicalize community ordering deterministically.
        ordered = sorted((sorted(c) for c in comms), key=lambda c: (-len(c), c[0]))
        node_to_cid = {nid: idx for idx, c in enumerate(ordered) for nid in c}
        label_vectors[int(sd)] = [node_to_cid[nid] for nid in node_order]
        mod_by_seed[int(sd)] = float(nx.community.modularity(g, comms, weight="weight"))
        cnt_by_seed[int(sd)] = len(ordered)

    # Stability across seeds via pairwise ARI.
    aris: list[float] = []
    for i in range(len(seed_list)):
        for j in range(i + 1, len(seed_list)):
            a = label_vectors[int(seed_list[i])]
            b = label_vectors[int(seed_list[j])]
            aris.append(float(adjusted_rand_score(a, b)))

    primary = int(seed_list[0])
    primary_labels = label_vectors[primary]
    mem_df = pd.DataFrame({
        "account_id": node_order,
        "community_id": [f"COMM_{lbl + 1:05d}" for lbl in primary_labels],
    })
    size_df = (
        mem_df.groupby("community_id", as_index=False)
        .size()
        .rename(columns={"size": "account_count"})
        .sort_values(["account_count", "community_id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    sizes = size_df["account_count"].to_numpy(dtype=float)

    return {
        "memberships": mem_df,
        "community_sizes": size_df,
        "seeds": [int(s) for s in seed_list],
        "primary_seed": primary,
        "modularity_by_seed": mod_by_seed,
        "community_count_by_seed": cnt_by_seed,
        "pairwise_ari_mean": round(float(np.mean(aris)), 4) if aris else None,
        "pairwise_ari_min": round(float(np.min(aris)), 4) if aris else None,
        "size_summary": {
            "count": int(len(sizes)),
            "min": int(sizes.min()),
            "median": float(np.median(sizes)),
            "p95": float(np.percentile(sizes, 95)),
            "max": int(sizes.max()),
        },
        "note": (
            "Communities reflect unsupervised shared-counterparty structure only; "
            "they are NOT confirmed criminal networks."
        ),
    }


def find_bounded_bipartite_paths(
    con: duckdb.DuckDBPyConnection,
    start_id: str,
    end_id: str,
    tx_source: str = "transactions",
    max_hops: int = MAX_ALLOWED_HOPS,
    max_nodes: int = 250,
    max_edges: int = 500,
    max_paths: int = 10,
    cutoff_ts: str | None = None,
    exclude_reversals: bool = False,
) -> dict:
    """Bounded shortest-path BFS strictly on the bipartite `ACCOUNT <-> COUNTERPARTY` graph.

    Enforces `1 <= max_hops <= 4`, node/edge expansion caps, cycle prevention,
    duplicate expansion prevention, and explicit `ACCT_*` / `CP_*` validation.
    """
    if not (1 <= max_hops <= MAX_ALLOWED_HOPS):
        raise ValueError(f"max_hops must be between 1 and {MAX_ALLOWED_HOPS}.")
    if max_nodes < 2 or max_edges < 1 or max_paths < 1:
        raise ValueError("max_nodes (>=2), max_edges (>=1), and max_paths (>=1) must be valid.")

    s_type = _infer_node_type(start_id)
    e_type = _infer_node_type(end_id)
    s_id = _validate_node_id(start_id, s_type)
    e_id = _validate_node_id(end_id, e_type)
    start_node = (s_type, s_id)
    end_node = (e_type, e_id)

    if start_node == end_node:
        return {
            "start": {"id": s_id, "node_type": s_type},
            "end": {"id": e_id, "node_type": e_type},
            "max_hops": max_hops,
            "paths": [[{"id": s_id, "node_type": s_type}]],
            "shortest_hops": 0,
            "nodes_expanded": 1,
            "edges_traversed": 0,
            "truncated": False,
        }

    where_sql = _where_tx_sql(cutoff_ts=cutoff_ts, exclude_reversals=exclude_reversals)
    neighbors_cache: dict[tuple[str, str], list[tuple[str, str]]] = {}

    def get_neighbors(node: tuple[str, str], remaining_edges: int) -> list[tuple[str, str]]:
        if node in neighbors_cache:
            return neighbors_cache[node]
        ntype, nid = node
        if ntype == "account":
            rows = con.execute(
                f"""
                SELECT DISTINCT counterparty_id
                FROM {tx_source}
                {where_sql}
                {"AND" if where_sql else "WHERE"} account_id = ?
                ORDER BY 1
                LIMIT ?
                """,
                [nid, max(remaining_edges, 1)],
            ).fetchall()
            nbrs = [("counterparty", str(r[0])) for r in rows]
        else:
            rows = con.execute(
                f"""
                SELECT DISTINCT account_id
                FROM {tx_source}
                {where_sql}
                {"AND" if where_sql else "WHERE"} counterparty_id = ?
                ORDER BY 1
                LIMIT ?
                """,
                [nid, max(remaining_edges, 1)],
            ).fetchall()
            nbrs = [("account", str(r[0])) for r in rows]
        neighbors_cache[node] = nbrs
        return nbrs

    # BFS layer by layer returning shortest simple paths up to `max_hops`.
    queue: deque[list[tuple[str, str]]] = deque([[start_node]])
    visited_nodes: set[tuple[str, str]] = {start_node}
    expanded: set[tuple[str, str]] = set()
    edges_traversed = 0
    truncated = False
    found_paths: list[list[tuple[str, str]]] = []
    shortest_hops: int | None = None

    while queue:
        path = queue.popleft()
        cur_hops = len(path) - 1
        if shortest_hops is not None and cur_hops >= shortest_hops:
            break
        if cur_hops >= max_hops:
            continue

        cur = path[-1]
        if cur in expanded:
            continue
        rem_edges = max_edges - edges_traversed
        if rem_edges <= 0 or len(visited_nodes) >= max_nodes:
            truncated = True
            break

        expanded.add(cur)
        nbrs = get_neighbors(cur, rem_edges)
        for nbr in nbrs:
            if edges_traversed >= max_edges:
                truncated = True
                break
            edges_traversed += 1
            if nbr in path:
                continue  # cycle guard
            if nbr == end_node:
                found_paths.append([*path, nbr])
                shortest_hops = cur_hops + 1
                if len(found_paths) >= max_paths:
                    break
                continue
            if cur_hops + 1 < max_hops:
                if nbr not in visited_nodes:
                    if len(visited_nodes) >= max_nodes:
                        truncated = True
                        break
                    visited_nodes.add(nbr)
                queue.append([*path, nbr])
        if len(found_paths) >= max_paths:
            break

    return {
        "start": {"id": s_id, "node_type": s_type},
        "end": {"id": e_id, "node_type": e_type},
        "max_hops": max_hops,
        "paths": [
            [{"id": nid, "node_type": nt} for nt, nid in p] for p in found_paths
        ],
        "shortest_hops": shortest_hops,
        "nodes_expanded": len(expanded),
        "edges_traversed": edges_traversed,
        "truncated": truncated,
    }


def compute_network_stats(
    edges_df: pd.DataFrame,
    components_df: pd.DataFrame,
    cp_map_df: pd.DataFrame | None = None,
    louvain_result: dict | None = None,
) -> dict:
    """Compute strictly measured descriptive statistics for the shared-CP network."""
    if edges_df.empty:
        return {
            "measured": {
                "account_count": 0,
                "counterparty_count": 0,
                "edge_count": 0,
                "density": 0.0,
                "degree_summary": {"min": 0, "median": 0.0, "p95": 0.0, "max": 0},
                "shared_cp_per_edge": {"min": 0, "median": 0.0, "p95": 0.0, "max": 0},
                "component_count_total": int(len(components_df)),
                "component_count_multi": int(
                    (components_df["account_count"] >= 2).sum()
                ) if not components_df.empty else 0,
                "largest_component_accounts": int(
                    components_df["account_count"].max()
                ) if not components_df.empty else 0,
                "community_summary": (
                    louvain_result["size_summary"] if louvain_result else None
                ),
            },
            "interpretation_note": (
                "All counts reflect observed shared-counterparty topology only; "
                "high connectivity does not imply fraudulent coordination."
            ),
        }

    g = _backbone_to_nx(edges_df)
    degs = np.array([d for _, d in g.degree()], dtype=float)
    scp = edges_df["shared_cp_cnt"].to_numpy(dtype=float)
    n_cps = int(cp_map_df["counterparty_id"].nunique()) if (
        cp_map_df is not None and not cp_map_df.empty
    ) else 0
    multi_comps = components_df[components_df["account_count"] >= 2] if not components_df.empty \
        else pd.DataFrame()

    return {
        "measured": {
            "account_count": int(g.number_of_nodes()),
            "counterparty_count": n_cps,
            "edge_count": int(g.number_of_edges()),
            "density": round(float(nx.density(g)), 6),
            "degree_summary": {
                "min": int(degs.min()),
                "median": float(np.median(degs)),
                "p95": float(np.percentile(degs, 95)),
                "max": int(degs.max()),
            },
            "shared_cp_per_edge": {
                "min": int(scp.min()),
                "median": float(np.median(scp)),
                "p95": float(np.percentile(scp, 95)),
                "max": int(scp.max()),
            },
            "component_count_total": int(len(components_df)),
            "component_count_multi": int(len(multi_comps)),
            "largest_component_accounts": int(
                components_df["account_count"].max()
            ) if not components_df.empty else 0,
            "community_summary": (
                louvain_result["size_summary"] if louvain_result else None
            ),
            "louvain_pairwise_ari_mean": (
                louvain_result["pairwise_ari_mean"] if louvain_result else None
            ),
        },
        "interpretation_note": (
            "All counts reflect observed shared-counterparty topology only; "
            "high connectivity does not imply fraudulent coordination."
        ),
    }
