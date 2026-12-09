-- Query 1: Dates with no enrichment

SELECT r.date
FROM weather_raw AS r
LEFT JOIN weather_enriched AS e
    ON r.date = e.date
WHERE e.date IS NULL
ORDER BY r.date;

-- Before transform:
-- Total rows: 366
-- First date: 2023-01-01
-- Last date: 2026-12-01

-- After transform:
-- Total rows: 0
-- Success. No rows returned.


-- Query 2: Good vs. not good

SELECT good_for_running, COUNT(*) AS total_days
FROM weather_enriched
GROUP BY good_for_running;

-- Result:
-- good_for_running | total_days
-- false            | 171
-- true             | 195


-- Reflection:

-- Before running the pipeline, there were 366 records
-- that needed enrichment. After running it, the query
-- returned no rows.

-- This shows that every date in weather_raw now has
-- a matching record in weather_enriched.

-- I ran the pipeline again and there were no new records
-- to process. The total row count stayed at 366, and no
-- additional LLM calls were needed.

-- The second query returned 195 good days and 171
-- days that were not good for running. The good-day count
-- matches my Python verification result.

-- I have 366 records instead of 365 because of the
-- extra test record I added during the Week 9 warmup.
