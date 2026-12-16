# Video link: https://drive.google.com/file/d/1q0fO6HMR4eR70o-UjQMsKcb-rAF_Nb95/view?usp=sharing

import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI
from prefect import task, flow
from supabase import create_client, Client

from weather_model.classifier import WeatherClassifier


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env")

API_URL = "https://archive-api.open-meteo.com/v1/archive"
LATITUDE = 37.3382
LONGITUDE = -121.8863
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"

WEATHER_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max"
]

SYSTEM_PROMPT = (
    "You are a running advisor. "
    "Use the weather data and the ML prediction to write "
    "exactly one sentence with a running recommendation and its reason. "
    "The weather data is historical, not a forecast. "
    "Do not change the ML prediction or add information "
    "that is not provided. Do not use headings or bullet points."
)


def get_client() -> Client:
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url or not key:
        raise ValueError("Missing Supabase credentials.")

    return create_client(url, key)


def create_user_message(weather: dict, prediction: dict) -> str:
    return (
        f"Date: {weather['date']}\n"
        f"Max temperature: {weather['temperature_2m_max']} C\n"
        f"Min temperature: {weather['temperature_2m_min']} C\n"
        f"Precipitation: {weather['precipitation_sum']} mm\n"
        f"Max wind speed: {weather['wind_speed_10m_max']} km/h\n"
        f"Good for running: {prediction['good_for_running']}\n"
        f"Probability of good: {prediction['confidence']:.2f}"
    )


def validate_summary(summary: str | None) -> bool:
    if not summary or not summary.strip():
        return False

    summary = summary.strip()
    sentences = re.split(r"(?<=[.!?])\s+", summary)

    return (
        len(sentences) == 1
        and "\n" not in summary
        and summary.endswith((".", "!", "?"))
    )


# Step 1: Extract

@task(retries=2, retry_delay_seconds=10)
def extract() -> list[dict]:
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(WEATHER_VARIABLES),
        "timezone": "America/Los_Angeles"
    }

    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()

    daily = response.json()["daily"]
    records = []

    for i in range(len(daily["time"])):
        record = {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i]
        }
        records.append(record)

    print(f"Extracted {len(records)} weather records.")
    return records


# Step 2: Load Raw

@task(retries=2, retry_delay_seconds=5)
def load_raw(records: list[dict]) -> None:
    supabase = get_client()

    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print(f"Upserted {len(response.data)} raw records.")


# Step 3: Transform

@task
def transform(records: list[dict]) -> list[dict]:
    supabase = get_client()

    response = (
        supabase.table("weather_enriched")
        .select("date")
        .execute()
    )

    enriched_dates = {row["date"] for row in response.data}

    unprocessed_records = [
        record for record in records
        if record["date"] not in enriched_dates
    ]

    print(f"Total extracted records: {len(records)}")
    print(f"Already enriched: {len(records) - len(unprocessed_records)}")
    print(f"Records to transform: {len(unprocessed_records)}")

    if not unprocessed_records:
        print("No new records to transform.")
        return []

    # ML prediction
    model_path = BASE_DIR / "models" / "weather_classifier.pkl"
    classifier = WeatherClassifier(str(model_path))
    predictions = classifier.predict(unprocessed_records)

    enrichment_records = []

    for record, prediction in zip(unprocessed_records, predictions):
        enrichment_record = {
            "date": record["date"],
            "good_for_running": prediction.label == "good",
            # Probability of the good class, even for a skip prediction.
            "confidence": prediction.probability
        }
        enrichment_records.append(enrichment_record)

    good_days = sum(
        1 for record in enrichment_records
        if record["good_for_running"]
    )

    print(f"Total ML predictions: {len(enrichment_records)}")
    print(f"Good days for running: {good_days}")

# LLM recommendation
    client = OpenAI()

    for i, (weather, record) in enumerate(
        zip(unprocessed_records, enrichment_records), start=1
    ):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": create_user_message(weather, record)
            }
        ]

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages
            )

            summary = response.choices[0].message.content

            if validate_summary(summary):
                record["llm_summary"] = summary.strip()
            else:
                print(f"Invalid summary for {record['date']}")
                record["llm_summary"] = "Recommendation unavailable."

        except Exception as e:
            print(
                f"LLM request failed for {record['date']}: "
                f"{type(e).__name__}"
            )
            record["llm_summary"] = "Recommendation unavailable."

        if i % 50 == 0:
            print(f"Enriched {i}/{len(enrichment_records)} records")

    print(f"Total enriched records: {len(enrichment_records)}")
    return enrichment_records


# Step 4: Load Enriched

@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records: list[dict]) -> None:
    if not enrichment_records:
        print("No new enrichment records to load.")
        return

    supabase = get_client()

    response = (
        supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )

    print(f"Upserted {len(response.data)} enrichment records.")


# ETL Flow

@flow(log_prints=True)
def weather_pipeline():
    records = extract()
    load_raw(records)
    enrichment_records = transform(records)
    load_enriched(enrichment_records)

    print("Weather ETL pipeline completed.")


if __name__ == "__main__":
    weather_pipeline()