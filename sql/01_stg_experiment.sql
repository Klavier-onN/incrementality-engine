-- 01_stg_experiment.sql
-- Staging: typed, trimmed read of the raw experiment extract.
-- Nothing is filtered here. Bad rows are flagged so they stay visible downstream.
--
-- Column names are the raw ones; renaming happens once, in the fact layer.
-- The metric rules applied here are documented in docs/01-metric-definitions.md.

CREATE OR REPLACE VIEW stg_experiment AS
SELECT
    trim(customer_id)                       AS customer_id,
    CAST(recency AS INTEGER)                AS recency_months,
    trim(history_segment)                   AS history_segment,
    CAST(history AS DOUBLE)                 AS history_spend,
    CAST(mens AS INTEGER)                   AS bought_mens,
    CAST(womens AS INTEGER)                 AS bought_womens,
    trim(zip_code)                          AS zip_code,
    CAST(newbie AS INTEGER)                 AS is_newbie,
    trim(channel)                           AS channel,
    trim(segment)                           AS segment,
    CAST(visit AS INTEGER)                  AS visited,
    CAST(conversion AS INTEGER)             AS converted,
    -- Rule: never a negative revenue. A negative reported spend is treated as zero
    -- and flagged, not dropped: dropping it would bias the arm it came from.
    CASE WHEN CAST(spend AS DOUBLE) < 0 THEN 0.0
         ELSE CAST(spend AS DOUBLE) END     AS revenue,
    CAST(spend AS DOUBLE) < 0               AS has_negative_spend_flag
FROM raw_experiment;