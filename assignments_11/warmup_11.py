from prefect import task, get_run_logger


# --- Prefect Question 1 ---

# A task is one part of the pipeline, like getting data
# from an API or saving data to a database.
# A flow connects the tasks and manages the whole pipeline.
# Prefect lets us track the state of each task, check its logs
# and set up retries.

# I wouldn't use @task for the Celsius to Fahrenheit function
# because it is just a simple calculation with no I/O.
# It doesn't need its own retries or logging.
# I would keep it as a regular Python function.


# --- Prefect Question 2 ---

@task(retries=3, retry_delay_seconds=30)
def call_api():
    pass


# --- Prefect Question 3 ---

# I would open the failed flow run in the Prefect UI
# and check the logs of the transform task.
# I would look at the error message and traceback to find
# out what went wrong and which line caused the error.
# I would also check the last log message to see how far
# the task got before it failed.

# Since extract and load_raw completed, the raw data was
# saved to Supabase. load_enriched didn't run because it
# depends on the output of transform.


# --- Production Question 1 ---

# raise_for_status() raises an HTTPError when the API
# returns a 4xx or 5xx error.
# If the API returns a 500 error, Prefect can retry the task.
# If all attempts fail, the dependent tasks won't run.

# If we only print an error message, the task can keep running
# and pass incorrect or missing data to the next task.
# Printing an error doesn't trigger a retry by itself.
# I would rather stop the pipeline than continue with bad data.


# --- Production Question 2 ---

# Upsert inserts a record if the date is new and updates
# the existing record if the date already exists.
# Since load_raw completed before the crash, all 365 records
# are already in weather_raw.

# When I run the pipeline again, upsert prevents duplicates
# and lets the pipeline continue to transform.
# If I used insert instead, I would get a duplicate key
# error because date is the primary key.
# With upsert, I don't need to delete the existing records.


# --- Production Question 3 ---

@task
def load_enriched(enrichment_records: list) -> None:
    get_run_logger().info(f"Upserted {len(enrichment_records)} enrichment records.")


# --- Production Question 4 ---

# The incremental check skips dates that are already enriched.
# If the data hasn't changed and there are no new dates,
# running the pipeline again keeps the existing results.
# This helps keep the enrichment step idempotent.

# Without this check, we would process all 365 records
# every time, which would increase API costs and runtime.
# I saw this in Week 10: my first run took almost seven
# minutes, but the second run finished in a few seconds.

# The LLM can also give different answers for the same data.
# We could overwrite a good summary with an incorrect one
# or a fallback message if an API call fails.
