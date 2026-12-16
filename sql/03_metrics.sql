-- 03_metrics.sql
-- Metric layer: per-arm rates and the sample-ratio-mismatch inputs.
--
-- Denominator is always "customers assigned to the arm" (intention-to-treat),
-- never "customers who received the e-mail". The decision being supported is
-- "should this population be assigned to the campaign", and assignment is the
-- action the business actually controls.

CREATE OR REPLACE VIEW metrics_arm AS
SELECT
    arm,
    COUNT(*)                                            AS n,
    SUM(visited)                                        AS visits,
    ROUND(100.0 * SUM(visited) / COUNT(*), 4)           AS visit_rate_pct,
    SUM(converted)                                      AS conversions,
    ROUND(100.0 * SUM(converted) / COUNT(*), 4)         AS conversion_rate_pct,
    SUM(revenue)                                        AS revenue_total,
    ROUND(AVG(revenue), 4)                              AS revenue_per_customer,
    ROUND(STDDEV_SAMP(revenue), 4)                      AS revenue_sd,
    ROUND(
        (SUM(revenue * revenue) - COUNT(*) * POWER(AVG(revenue), 2))
        / NULLIF(COUNT(*) - 1, 0), 4
    )                                                   AS revenue_var,
    SUM(CASE WHEN has_negative_spend_flag       THEN 1 ELSE 0 END) AS negative_spend_rows,
    SUM(CASE WHEN conversion_without_visit_flag THEN 1 ELSE 0 END) AS conv_without_visit_rows,
    SUM(CASE WHEN conversion_without_spend_flag THEN 1 ELSE 0 END) AS conv_without_spend_rows
FROM fct_experiment
GROUP BY arm
ORDER BY arm;

-- Sample ratio mismatch: observed arm sizes against the equal three-way design.
-- chi2_component sums to the goodness-of-fit statistic with k-1 = 2 degrees of freedom.
CREATE OR REPLACE VIEW metrics_srm AS
WITH counts AS (
    SELECT arm, COUNT(*) AS observed FROM fct_experiment GROUP BY arm
),
design AS (
    SELECT SUM(observed) AS total, COUNT(*) AS k FROM counts
)
SELECT
    c.arm,
    c.observed,
    ROUND(d.total / d.k, 2)                             AS expected,
    ROUND(
        POWER(c.observed - d.total / d.k, 2) / (d.total / d.k), 6
    )                                                   AS chi2_component
FROM counts c, design d
ORDER BY c.arm;

-- Per-history-segment view: the basis for the targeting curve.
-- Ranking these by uplift is the non-model baseline the uplift learners must beat.
CREATE OR REPLACE VIEW metrics_segment AS
SELECT
    history_segment,
    arm,
    COUNT(*)                                            AS n,
    ROUND(AVG(revenue), 4)                              AS revenue_per_customer,
    ROUND(STDDEV_SAMP(revenue), 4)                      AS revenue_sd,
    ROUND(100.0 * AVG(converted), 4)                    AS conversion_rate_pct,
    ROUND(100.0 * AVG(visited), 4)                      AS visit_rate_pct
FROM fct_experiment
GROUP BY history_segment, arm
ORDER BY history_segment, arm;

-- Data quality summary: how many rows carry each flag, per arm.
CREATE OR REPLACE VIEW metrics_quality AS
SELECT
    arm,
    COUNT(*)                                            AS n,
    SUM(CASE WHEN has_negative_spend_flag       THEN 1 ELSE 0 END) AS negative_spend,
    SUM(CASE WHEN conversion_without_visit_flag THEN 1 ELSE 0 END) AS conversion_without_visit,
    SUM(CASE WHEN conversion_without_spend_flag THEN 1 ELSE 0 END) AS conversion_without_spend
FROM fct_experiment
GROUP BY arm
ORDER BY arm;