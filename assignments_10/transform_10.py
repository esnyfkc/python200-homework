# Video link: https://drive.google.com/file/d/1kPW27Wcs4GfuP5K1JOSi9QJ8KBJMqWzo/view?usp=sharing

import os
import re
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client, Client
from openai import OpenAI
from prefect import task, flow

from weather_model.classifier import WeatherClassifier


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")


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


# Step 1: Incremental Read

@task
def read_weather() -> list[dict]:
    supabase = get_client()

    raw_response = (
        supabase.table("weather_raw")
        .select("*")
        .execute()
    )

    raw_records = raw_response.data

    enriched_response = (
        supabase.table("weather_enriched")
        .select("date")
        .execute()
    )

    enriched_dates = {
        row["date"] for row in enriched_response.data
    }

    unprocessed_records = [
        row for row in raw_records
        if row["date"] not in enriched_dates
    ]

    print(f"Total raw records: {len(raw_records)}")
    print(f"Already enriched: {len(enriched_dates)}")
    print(f"Records to process: {len(unprocessed_records)}")

    return unprocessed_records

# Step 2: ML Transform

@task
def classify_weather(records: list[dict]) -> list[dict]:
    if not records:
        print("No new records to classify.")
        return []

    model_path = BASE_DIR / "models" / "weather_classifier.pkl"
    classifier = WeatherClassifier(str(model_path))

    predictions = classifier.predict(records)

    enriched_records = []

    for record, prediction in zip(records, predictions):
        enriched_record = {
            "date": record["date"],
            "good_for_running": prediction.label == "good",
            "confidence": prediction.probability
        }

        enriched_records.append(enriched_record)

    good_days = sum(
        1 for row in enriched_records
        if row["good_for_running"]
    )

    # The probability is for the good class, even for a skip prediction.
    confidences = [
        row["confidence"] for row in enriched_records
    ]

    print(f"Total predictions: {len(enriched_records)}")
    print(f"Good days for running: {good_days}")
    print(
        f"Confidence range: "
        f"{min(confidences):.4f} - {max(confidences):.4f}"
    )

    return enriched_records


# Step 3: LLM Transform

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


@task
def enrich_weather(
    records: list[dict],
    enriched_records: list[dict]
) -> list[dict]:

    if not enriched_records:
        print("No new records to enrich.")
        return []

    client = OpenAI()

    weather_by_date = {
        record["date"]: record for record in records
    }

    for i, record in enumerate(enriched_records, start=1):
        weather = weather_by_date[record["date"]]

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
            print(f"Enriched {i}/{len(enriched_records)} records")

    print(f"Total enriched records: {len(enriched_records)}")

    return enriched_records

# Step 4: Load

@task
def load_weather(enriched_records: list[dict]) -> None:
    if not enriched_records:
        print("No new records to load.")
        return

    supabase = get_client()

    response = (
        supabase.table("weather_enriched")
        .upsert(enriched_records, on_conflict="date")
        .execute()
    )

    print(f"Upserted {len(response.data)} records.")

# Step 5: Verify

def verify_weather(supabase: Client) -> None:
    response = (
        supabase.table("weather_enriched")
        .select(
            "date, good_for_running, confidence, llm_summary",
            count="exact"
        )
        .order("date")
        .execute()
    )

    records = response.data

    good_days = sum(
        1 for record in records
        if record["good_for_running"]
    )

    unavailable_summaries = sum(
        1 for record in records
        if record["llm_summary"] == "Recommendation unavailable."
    )

    print("\n--- Verification ---")
    print(f"Total enriched records: {response.count}")

    print("\nSample records:")

    for record in records[:5]:
        print(record)

    print(f"\nGood days for running: {good_days}")
    print(f"Unavailable recommendations: {unavailable_summaries}")


# LLM Summary Review

# The five sample recommendations from my first full run
# agreed with the ML predictions.

# I liked the recommendation for 2023-01-02 because it was
# one sentence and explained the skip prediction using
# temperature, precipitation and wind.

# The recommendation for 2023-01-01 matched the weather data
# and the prediction, but it had several sentences and headings.

# I think the model tried to explain the prediction in more
# detail even though I asked for one sentence.
# I added a basic validation check and made the prompt clearer
# for future records. The old summaries are still in the database.

# Step 6: SQL Verification
# See verify_10.sql for the before and after results.

# Step 7: Orchestrate with Prefect

@flow(log_prints=True)
def weather_pipeline():
    records = read_weather()

    enriched_records = classify_weather(records)

    enriched_records = enrich_weather(
        records,
        enriched_records
    )

    load_weather(enriched_records)

    verify_weather(get_client())


# Step 8: Reflection

# I trained my ML model using weather data from San Jose,
# and I also chose San Jose for my Week 9 pipeline.
# If I used data from a different city, the model might not
# have the same accuracy because the weather patterns and
# feature distributions could be different.
# I would test the model with labeled data from that city first.

# The LLM doesn't change the ML prediction in my pipeline.
# It only adds a recommendation based on the prediction
# and the weather conditions.
# However, the text can still disagree with the prediction,
# so it is important to check the summaries.

# If I had 50,000 records, my main concerns would be cost
# and processing time, especially for the LLM calls.
# My first full run took almost seven minutes, mostly for the LLM.
# The second run took only a few seconds and made no LLM calls.
# I would use incremental processing to avoid repeated calls,
# and process API requests in batches to manage cost and time.
# I would also add pagination when reading from Supabase and
# save results in smaller batches so a failure doesn't lose all the work.


if __name__ == "__main__":
    weather_pipeline()