-- Query 1: Raw table summary

SELECT
    COUNT(*) AS total_records,
    MAX(loaded_at) AS latest_loaded_at
FROM weather_raw;

-- Result:
-- total_records: 366
-- latest_loaded_at: 2026-12-02 06:27:18.018407+00


-- Query 2: Enriched table summary

SELECT
    COUNT(*) AS total_records,
    MAX(enriched_at) AS latest_enriched_at,
    ROUND(
        100.0 * (
            SELECT COUNT(*)
            FROM weather_enriched
            WHERE good_for_running = true
        ) / COUNT(*),
        1
    ) AS good_running_percentage
FROM weather_enriched;

-- Result:
-- total_records: 366
-- latest_enriched_at: 2026-12-09 05:59:55.832255+00
-- good_running_percentage: 53.3


-- Reflection

-- Neither timestamp is from my Week 11 run on December 15.
-- loaded_at is still from Week 9 because DEFAULT now()
-- sets a timestamp for new rows, but doesn't automatically
-- update it when an existing row is updated.
-- I didn't set loaded_at in my upsert.

-- enriched_at is still from Week 10 because my transform
-- task skipped all the dates that were already enriched.
-- No new enrichment records were saved.

-- Both tables have 366 records because I still have
-- the extra test record from Week 9.

-- I expected San Jose to have many good running days, so
-- 53.3% seems reasonable to me. Even with mild weather,
-- some days can be too hot, rainy or windy for my model.
