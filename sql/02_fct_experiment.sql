-- 02_fct_experiment.sql
-- Fact layer: one row per customer, arm resolved to explicit treatment indicators,
-- and the two internal consistency flags the metric definitions require.

CREATE OR REPLACE VIEW fct_experiment AS
SELECT
    customer_id,
    segment                                             AS arm,
    CASE WHEN segment = 'No E-Mail' THEN 0 ELSE 1 END   AS treated_any,
    CASE WHEN segment = 'Mens E-Mail'   THEN 1 ELSE 0 END AS treated_mens,
    CASE WHEN segment = 'Womens E-Mail' THEN 1 ELSE 0 END AS treated_womens,
    recency_months,
    history_segment,
    history_spend,
    zip_code,
    channel,
    is_newbie,
    bought_mens,
    bought_womens,
    visited,
    converted,
    revenue,
    has_negative_spend_flag,
    -- Internal inconsistencies in the source. Flagged, never corrected:
    -- a conversion with no recorded visit still counts as a conversion,
    -- because deleting it would understate the conversion rate.
    (converted = 1 AND visited = 0)                     AS conversion_without_visit_flag,
    (converted = 1 AND revenue <= 0)                    AS conversion_without_spend_flag
FROM stg_experiment;