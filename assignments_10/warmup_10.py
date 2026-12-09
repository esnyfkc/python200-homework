import time


# ML vs. LLM in Pipelines

# --- ML/LLM Question 1 ---

# In this pipeline, the ML model predicts whether a day is
# good for running or not using four weather features.
# It returns a label (good or skip) and a probability.

# The LLM uses the weather data and the ML prediction
# to write a one-sentence recommendation.

# I wouldn't use an LLM for the prediction because our ML
# model was already trained for this task. An LLM might give
# different answers for the same input. It would also be
# slower and cost more because of the API calls.

# Our ML model can make predictions, but it cannot generate
# text. That's why we use the LLM to write the recommendation.


# --- ML/LLM Question 2 ---

# 1. Deterministic code: Python's datetime module can find
# the day of the week without making a prediction.

# 2. LLM: It can read a job description and classify the
# position based on the required skills and experience.

# 3. ML: We can train a model to predict customer churn
# because we already have numeric features and labeled data.

# 4. Deterministic code: We can use a dictionary to map
# known variations of a city name to one standard name.

# 5. Deterministic code: We just need to sum the numbers
# without using ML or an LLM.


# --- ML/LLM Question 3 ---

# Incremental processing means processing only new or
# changed records instead of processing everything again.

# In this pipeline, we compare the dates in weather_raw
# with the dates in weather_enriched to find which records
# haven't been processed yet.

# If we process all 365 records every time, we will make
# unnecessary API calls and increase the cost and processing time.

# Also, the LLM might generate a different recommendation
# for the same weather data or return a fallback after an error.
# We might end up changing records that were already processed correctly.


# Prompt Design

# --- Prompt Question 1 ---

TWO_SENTENCE_SYSTEM_PROMPT = (
    "You are a running advisor. "
    "Use the weather data and the ML prediction to write "
    "exactly two sentences. "
    "In the first sentence, state whether the day is good "
    "for running or not based on the ML prediction. "
    "In the second sentence, explain why using the weather conditions. "
    "Do not change the ML prediction."
)

# For validation, I would change the expected sentence count
# from one to exactly two sentences.

# I wouldn't just count the periods because weather values
# like 12.5°C also contain a period.

# I would use regex to separate sentences at punctuation
# followed by whitespace and reject empty responses or
# responses that don't contain exactly two sentences.


# --- Prompt Question 2 ---

def call_with_retry(client, messages, max_retries=3):
    # Try once, then retry up to max_retries times.
    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages
            )
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {type(e).__name__}")

            if attempt < max_retries:
                time.sleep(2)

    return None


# I would use this function when making API calls in a pipeline.
# Sometimes an API call can fail because of a connection
# problem or a rate limit.

# Instead of stopping the whole pipeline, we can wait
# two seconds and try again.

# If all attempts fail, we return None and use a fallback
# value so the pipeline can continue processing other records.

# In production, I would only retry temporary errors because
# retrying an invalid API key wouldn't solve the problem.