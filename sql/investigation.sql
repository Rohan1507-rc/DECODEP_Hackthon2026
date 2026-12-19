-- MULEGUARD AI — SQL investigation queries for mule-account analysis.
--
-- These run against a normalised transaction table `txns` with columns:
--   ts, from_account, to_account, from_bank, to_bank, amount,
--   payment_currency, is_laundering
-- (scripts/run_investigation.py registers it from the raw CSV or the mock).
--
-- Monetary columns are ALWAYS grouped or matched by payment_currency so
-- incompatible currencies are never summed or compared without FX conversion.
--
-- On real data the hard confound is legitimate high-throughput accounts (processors,
-- exchanges) that move huge volume through many counterparties. Raw burst surfaces
-- them, so the fan queries also report burst_concentration: the share of an account's
-- activity that falls in its single busiest window. A mule's burst is concentrated
-- (near 1); a legit hub is busy all the time (near 0). The is_laundering column is
-- shown only to see how the structural view lines up with truth; ranking never uses it.

-- 1. Fan-in collectors: top 25 DISTINCT accounts by 3-day inflow burst, with
--    per-currency value breakdown (never summing incompatible currencies).
-- name: fan_in_collectors
WITH burst AS (
    SELECT to_account AS account, ts,
           COUNT(*) OVER (PARTITION BY to_account ORDER BY ts
                          RANGE BETWEEN INTERVAL 3 DAY PRECEDING AND CURRENT ROW) AS w_in
    FROM txns
),
peak AS (
    SELECT account, MAX(w_in) AS peak_inflows_3d
    FROM burst
    GROUP BY account
    HAVING MAX(w_in) >= 5
),
cur_agg AS (
    SELECT to_account AS account, payment_currency,
           ROUND(SUM(amount), 2) AS cur_val
    FROM txns GROUP BY to_account, payment_currency
),
tot AS (
    SELECT to_account AS account,
           COUNT(*) AS total_in,
           ROUND(AVG(is_laundering), 3) AS laundering_share
    FROM txns GROUP BY to_account
),
cur_summary AS (
    SELECT account,
           STRING_AGG(payment_currency || ': ' || CAST(cur_val AS VARCHAR), ' | '
                      ORDER BY payment_currency) AS in_value_by_currency
    FROM cur_agg GROUP BY account
)
SELECT p.account,
       p.peak_inflows_3d,
       t.total_in,
       ROUND(p.peak_inflows_3d * 1.0 / t.total_in, 2) AS burst_concentration,
       c.in_value_by_currency,
       t.laundering_share
FROM peak p
JOIN tot t ON t.account = p.account
JOIN cur_summary c ON c.account = p.account
ORDER BY p.peak_inflows_3d DESC, burst_concentration DESC, p.account ASC
LIMIT 25;

-- 2. Fan-out distributors: top 25 DISTINCT accounts by 3-day outflow burst, with
--    per-currency value breakdown (never summing incompatible currencies).
-- name: fan_out_distributors
WITH burst AS (
    SELECT from_account AS account, ts,
           COUNT(*) OVER (PARTITION BY from_account ORDER BY ts
                          RANGE BETWEEN INTERVAL 3 DAY PRECEDING AND CURRENT ROW) AS w_out
    FROM txns
),
peak AS (
    SELECT account, MAX(w_out) AS peak_outflows_3d
    FROM burst
    GROUP BY account
    HAVING MAX(w_out) >= 5
),
cur_agg AS (
    SELECT from_account AS account, payment_currency,
           ROUND(SUM(amount), 2) AS cur_val
    FROM txns GROUP BY from_account, payment_currency
),
tot AS (
    SELECT from_account AS account,
           COUNT(*) AS total_out,
           ROUND(AVG(is_laundering), 3) AS laundering_share
    FROM txns GROUP BY from_account
),
cur_summary AS (
    SELECT account,
           STRING_AGG(payment_currency || ': ' || CAST(cur_val AS VARCHAR), ' | '
                      ORDER BY payment_currency) AS out_value_by_currency
    FROM cur_agg GROUP BY account
)
SELECT p.account,
       p.peak_outflows_3d,
       t.total_out,
       ROUND(p.peak_outflows_3d * 1.0 / t.total_out, 2) AS burst_concentration,
       c.out_value_by_currency,
       t.laundering_share
FROM peak p
JOIN tot t ON t.account = p.account
JOIN cur_summary c ON c.account = p.account
ORDER BY p.peak_outflows_3d DESC, burst_concentration DESC, p.account ASC
LIMIT 25;

-- 3. Rapid pass-through: money forwarded within a day of arriving, matching the
--    currency and amount actually received. Restricted to moderate-degree accounts.
-- name: rapid_passthrough
WITH deg AS (
    SELECT account, COUNT(*) AS cnt FROM (
        SELECT from_account AS account FROM txns
        UNION ALL SELECT to_account AS account FROM txns
    ) GROUP BY account
),
active AS (SELECT account FROM deg WHERE cnt BETWEEN 2 AND 200)
SELECT i.to_account                       AS account,
       i.receiving_currency               AS currency,
       COUNT(*)                           AS uturn_events,
       ROUND(SUM(o.amount_paid), 2)       AS forwarded_value,
       ROUND(AVG(EXTRACT(EPOCH FROM (o.ts - i.ts)) / 3600.0), 1) AS avg_hours_held
FROM txns i
JOIN txns o
    ON o.from_account = i.to_account
   AND o.payment_currency = i.receiving_currency
   AND o.ts > i.ts
   AND o.ts <= i.ts + INTERVAL 24 HOUR
   AND o.amount_paid BETWEEN 0.8 * i.amount_received AND 1.2 * i.amount_received
WHERE i.to_account IN (SELECT account FROM active)
GROUP BY i.to_account, i.receiving_currency
HAVING COUNT(*) >= 2
ORDER BY forwarded_value DESC
LIMIT 25;

-- 4. Two-hop layering: A -> B -> C where B forwards soon after receiving in the
--    same currency it received. Middle account restricted to moderate degree.
-- name: layering_two_hop
WITH deg AS (
    SELECT account, COUNT(*) AS cnt FROM (
        SELECT from_account AS account FROM txns
        UNION ALL SELECT to_account AS account FROM txns
    ) GROUP BY account
),
active AS (SELECT account FROM deg WHERE cnt BETWEEN 2 AND 200)
SELECT a.from_account                     AS source,
       b.from_account                     AS middle,
       b.to_account                       AS destination,
       a.receiving_currency               AS currency,
       ROUND(a.amount_received, 2)        AS amount_in,
       ROUND(b.amount_paid, 2)            AS amount_out,
       ROUND(EXTRACT(EPOCH FROM (b.ts - a.ts)) / 3600.0, 1) AS hours_between
FROM txns a
JOIN txns b
    ON b.from_account = a.to_account
   AND b.payment_currency = a.receiving_currency
   AND b.ts > a.ts
   AND b.ts <= a.ts + INTERVAL 48 HOUR
   AND b.amount_paid BETWEEN 0.85 * a.amount_received AND 1.0 * a.amount_received
WHERE a.from_account <> b.to_account
  AND b.from_account IN (SELECT account FROM active)
ORDER BY amount_in DESC
LIMIT 25;

-- 5. Cross-bank movement: value leaving each bank to other banks, per currency.
-- name: cross_bank_flow
SELECT from_bank, to_bank, payment_currency,
       COUNT(*)                           AS transfers,
       ROUND(SUM(amount), 2)              AS total_moved,
       ROUND(AVG(is_laundering), 3)       AS laundering_share
FROM txns
WHERE from_bank <> to_bank
GROUP BY from_bank, to_bank, payment_currency
ORDER BY total_moved DESC
LIMIT 25;

-- 6. Value concentration: accounts by the laundered value they touched, per currency.
-- name: value_concentration
SELECT account, payment_currency,
       ROUND(SUM(amount), 2)              AS laundered_value,
       COUNT(*)                           AS laundering_transfers
FROM (
    SELECT from_account AS account, payment_currency, amount FROM txns WHERE is_laundering = 1
    UNION ALL
    SELECT to_account AS account, payment_currency, amount FROM txns WHERE is_laundering = 1
)
GROUP BY account, payment_currency
ORDER BY laundered_value DESC
LIMIT 25;
