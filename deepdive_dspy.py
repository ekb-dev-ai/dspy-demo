import dspy
import json
from typing import Optional

# Configure the language model
lm = dspy.LM(
    model="ollama/gemma3:27b",
    api_base="http://localhost:11434",
    api_key="ollama",
    max_tokens=2000,
)

dspy.configure(lm=lm)

print("DSPy configured. LM ready.")

import os
from openai import OpenAI  # or use requests directly

# THE TRADITIONAL WAY
SENTIMENT_PROMPT = """You are an expert text analyst specializing in sentiment analysis.
Your task is to classify the sentiment of the following product review.

Think carefully about:
- The overall tone (positive/negative/neutral)
- The confidence level based on how strongly the sentiment is expressed
- Key phrases that indicate the sentiment

Respond ONLY in this exact JSON format:
{{
    "sentiment": "positive|negative|neutral",
    "confidence": 0.0-1.0,
    "key_phrases": ["phrase1", "phrase2"],
    "reasoning": "brief explanation"
}}

Review to classify:
{review}"""

def classify_traditional(review: str) -> dict:
    # Point the client at your local Ollama server
    client = OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama",  # required but ignored by Ollama
    )

    response = client.chat.completions.create(
        model="gemma3:27b",  # match your pulled model
        messages=[
            {"role": "user", "content": SENTIMENT_PROMPT.format(review=review)}
        ]
    )

    content = response.choices[0].message.content

    # Hope the model returned valid JSON
    try:
        # Strip markdown code blocks if model added them
        content = content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        return json.loads(content)
    except json.JSONDecodeError:
        # Model ignored format instructions — now what?
        return {"error": "Model did not return valid JSON", "raw": content}


# THE DSPY WAY
class SentimentSignature(dspy.Signature):
    """Classify the sentiment of a product review."""
    review: str = dspy.InputField()
    sentiment: str = dspy.OutputField(
        desc="positive, negative, or neutral"
    )
    confidence: float = dspy.OutputField(
        desc="confidence score between 0.0 and 1.0"
    )
    key_phrases: list[str] = dspy.OutputField(
        desc="list of phrases that indicate the sentiment"
    )
    reasoning: str = dspy.OutputField(
        desc="brief explanation of the classification"
    )

classifier = dspy.ChainOfThought(SentimentSignature)

def classify_dspy(review: str):
    return classifier(review=review)

test_reviews = [
    "This laptop is absolutely incredible, best purchase I've made all year.",
    "Arrived damaged, customer service ignored my emails for two weeks.",
    "It's okay. Does what it says on the box.",
    "Battery life is terrible but the screen is gorgeous.",  # mixed sentiment
    "."
]

print("=== Traditional Results ===")
for review in test_reviews:
    result = classify_traditional(review)
    print(f"\nReview: {review}")
    print(f"Sentiment: {result.get('sentiment', None)}")
    print(f"Confidence: {result.get('confidence', None)}")
    print(f"Key phrases: {result.get('key_phrases', None)}")
    print(f"Reasoning: {result.get('reasoning', None)}")

print("=== DSPy Results ===")
for review in test_reviews:
    result = classify_dspy(review)
    print(f"\nReview: {review}")
    print(f"Sentiment: {result.sentiment}")
    print(f"Confidence: {result.confidence}")
    print(f"Key phrases: {result.key_phrases}")
    print(f"Reasoning: {result.reasoning}")