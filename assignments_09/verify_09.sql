-- Query 1: Row count and date range

SELECT
    COUNT(*) AS total_rows,
    MIN(date) AS earliest_date,
    MAX(date) AS latest_date
FROM weather_raw;

-- Result:
-- total_rows | earliest_date | latest_date
-- 366        | 2023-01-01    | 2026-12-01


-- Query 2: Missing values

SELECT COUNT(*) AS missing_rows
FROM weather_raw
WHERE temperature_2m_max IS NULL
    OR temperature_2m_min IS NULL
    OR precipitation_sum IS NULL
    OR wind_speed_10m_max IS NULL;

-- Result:
-- missing_rows
-- 0


-- Reflection:
-- The row count and date range from SQL match my Python results.
-- I expected 365 records for 2023, but the table has 366 rows.
-- The latest date is 2026-12-01 instead of 2023-12-31 because
-- I inserted a test record during the warmup.
-- I ran the pipeline twice, and the row count stayed the same.
-- The missing values query also returned 0.