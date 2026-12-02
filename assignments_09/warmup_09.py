import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from supabase import Client, create_client


# --- Supabase Connection ---

# Q1
# supabase-py needs the project URL and an API key. For this course,
# we use the anon key. Both can be found in Project Settings -> API
# in the Supabase dashboard.
#
# I should not hardcode them because the code may be pushed to GitHub.
# Keeping them in a .env file that is ignored by Git keeps the
# credentials out of the repo.


# Q2
def get_client() -> Client:
    """Load Supabase credentials and return a client."""
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(env_path)

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    missing = [
        name
        for name, value in [
            ("SUPABASE_URL", url),
            ("SUPABASE_KEY", key),
        ]
        if not value
    ]

    if missing:
        raise RuntimeError(
            f"Missing environment variable(s): {', '.join(missing)}. "
            "Check your .env file."
        )

    return create_client(url, key)


# Q3
# Row Level Security (RLS) uses policies to control which rows
# a user can read, insert, update, or delete.
#
# We disabled it for this course to keep things simple and focus
# on learning how to work with the database.
#
# I would keep it enabled in an application with multiple users,
# like a notes app, and use policies so users can only access
# their own data.


# --- supabase-py CRUD ---

# CRUD Q1
def insert_test_record(supabase: Client) -> list[dict]:
    """Insert a test record for today's date."""
    record = {
        "date": date.today().isoformat(),
        "temperature_2m_max": 14.2,
        "temperature_2m_min": 5.8,
        "precipitation_sum": 1.3,
        "wind_speed_10m_max": 16.4,
    }

    response = supabase.table("weather_raw").insert(record).execute()
    print("Inserted:", response.data)
    return response.data


# Tested successfully on 2026-12-01.
#
# Running this function twice on the same day would cause a
# duplicate key error because date is the primary key.
# Using upsert with on_conflict="date" would make it safe
# to run multiple times.


# CRUD Q2
def get_records_by_date_range(
    supabase: Client, start: str, end: str
) -> list[dict]:
    """Return records within the given date range."""
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .order("date")
        .execute()
    )
    return response.data


# CRUD Q3
# insert adds new records and raises an error if the primary key
# already exists. upsert inserts new records or updates existing ones.
#
# I would use insert when a duplicate record means something went wrong,
# like logging a one-time event. I would use upsert when loading weather
# data because I may need to run the pipeline multiple times.

def safe_upsert(supabase: Client, records: list[dict]) -> list[dict]:
    """Upsert records using date as the conflict key."""
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print(f"Upserted {len(response.data)} rows into weather_raw")
    return response.data


# --- Idempotency ---

# Idempotency Q1
# Idempotency is important because a pipeline can fail, and we may
# need to run it again without creating duplicate records.
#
# For example, if a pipeline loads 200 out of 365 weather records
# and crashes, running it again with insert can cause duplicate
# key errors. With upsert, existing records are updated and missing
# records are inserted without creating duplicates.


if __name__ == "__main__":
    supabase = get_client()
    print("Supabase connection successful")

    # CRUD Q1 - Already tested successfully.
    # Commented out to avoid duplicate key errors.
    # insert_test_record(supabase)

    # CRUD Q2
    test_date = "2026-12-01"
    rows = get_records_by_date_range(supabase, test_date, test_date)

    print(f"Found {len(rows)} rows:")
    for row in rows:
        print(row)

    # CRUD Q3
    records = [{
        "date": test_date,
        "temperature_2m_max": 15.0,
        "temperature_2m_min": 5.8,
        "precipitation_sum": 1.3,
        "wind_speed_10m_max": 16.4,
    }]

    safe_upsert(supabase, records)

    # Verify the updated record
    rows = get_records_by_date_range(supabase, test_date, test_date)
    print("After upsert:", rows)
