# Video link: https://drive.google.com/file/d/1xYJaCiHYCU4UfYq4ozsTN84lZMtzTsPY/view?usp=sharing

import requests
from supabase import Client

from warmup_09 import get_client


# --- Extract ---

def extract_weather() -> dict:
    """Fetch daily weather data for San Jose for 2023."""
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": 37.3382,
        "longitude": -121.8863,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "wind_speed_10m_max",
        ],
        "timezone": "America/Los_Angeles",
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    print("Weather data received successfully.")
    print(f"Number of days: {len(data['daily']['time'])}")

    return data


# --- Transform ---

def transform_weather(data: dict) -> list[dict]:
    """Convert columnar weather data into row dictionaries."""
    daily = data["daily"]
    records = []

    for i in range(len(daily["time"])):
        record = {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
        }

        records.append(record)

    print(f"Total records: {len(records)}")
    print("First record:", records[0])
    print("Last record:", records[-1])

    return records


# I expected 365 records because 2023 was not a leap year.
# I received 365 records, which matches what I expected.


# --- Load ---

def load_weather(supabase: Client, records: list[dict]) -> None:
    """Load weather records into Supabase."""
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print(f"Upserted {len(response.data)} records into weather_raw.")


# I ran the script twice, and the row count stayed at 366.
# This shows that the load step is idempotent because upsert
# updates existing records instead of creating duplicates.
# The extra row is the test record I added during the warmup.


# --- Verify ---

def verify_weather(supabase: Client) -> None:
    """Verify the loaded weather data."""
    response = (
        supabase.table("weather_raw")
        .select("*", count="exact")
        .order("date")
        .execute()
    )

    rows = response.data

    print("\n--- Verification ---")
    print(f"Total rows: {response.count}")
    print(f"Earliest date: {rows[0]['date']}")
    print(f"Latest date: {rows[-1]['date']}")

    july_record = (
        supabase.table("weather_raw")
        .select("*")
        .eq("date", "2023-07-04")
        .execute()
    )

    print("Record for 2023-07-04:", july_record.data)


if __name__ == "__main__":
    data = extract_weather()
    records = transform_weather(data)

    supabase = get_client()
    load_weather(supabase, records)
    verify_weather(supabase)
