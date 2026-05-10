# Training examples — (input, expected output) pairs
import dspy

from deepdive_dspy import SentimentSignature
# Configure the language model
lm = dspy.LM(
    model="ollama/gemma3:27b",
    api_base="http://localhost:11434",
    api_key="ollama",
    max_tokens=2000,
)

dspy.configure(lm=lm)

print("DSPy configured. LM ready.")

trainset = [
    dspy.Example(
        review="Absolutely love this product, exceeded all expectations!",
        sentiment="positive",
        confidence=0.95
    ).with_inputs("review"),
    dspy.Example(
        review="Complete waste of money. Broke after two days.",
        sentiment="negative",
        confidence=0.98
    ).with_inputs("review"),
    dspy.Example(
        review="It's fine. Nothing special but does the job.",
        sentiment="neutral",
        confidence=0.75
    ).with_inputs("review"),
    dspy.Example(
        review="Fast shipping! Product is okay but not as described.",
        sentiment="neutral",
        confidence=0.65
    ).with_inputs("review"),
    dspy.Example(
        review="Terrible quality, falling apart, do not buy.",
        sentiment="negative",
        confidence=0.99
    ).with_inputs("review"),
    dspy.Example(
        review="Changed my life. Worth every penny.",
        sentiment="positive",
        confidence=0.97
    ).with_inputs("review"),
    dspy.Example(
        review="Meh. Expected more based on the reviews.",
        sentiment="negative",
        confidence=0.60
    ).with_inputs("review"),
    dspy.Example(
        review="Great product for the price point.",
        sentiment="positive",
        confidence=0.85
    ).with_inputs("review"),
]

# Validation set — held out from optimizer
valset = [
    dspy.Example(
        review="Surprisingly good for the price.",
        sentiment="positive",
        confidence=0.80
    ).with_inputs("review"),
    dspy.Example(
        review="Doesn't work as advertised. Very disappointed.",
        sentiment="negative",
        confidence=0.90
    ).with_inputs("review"),
    dspy.Example(
        review="Average product. Gets the job done.",
        sentiment="neutral",
        confidence=0.70
    ).with_inputs("review"),
]

def sentiment_metric(example, prediction, trace=None):
    """
    Score a prediction against the expected output.
    Returns a float between 0 and 1.
    """
    # Primary metric: sentiment classification accuracy
    sentiment_correct = (
        prediction.sentiment.lower().strip() ==
        example.sentiment.lower().strip()
    )

    # Secondary metric: confidence calibration
    # Penalize if confidence is way off from expected
    try:
        conf_diff = abs(float(prediction.confidence) - float(example.confidence))
        confidence_score = max(0, 1 - conf_diff)
    except (ValueError, TypeError):
        confidence_score = 0

    # Weight: 80% accuracy, 20% calibration
    score = (0.8 * int(sentiment_correct)) + (0.2 * confidence_score)
    return score


# Baseline — unoptimized classifier
baseline_classifier = dspy.ChainOfThought(SentimentSignature)

# Evaluate baseline on validation set
print("=== Baseline Performance ===")
baseline_scores = []
for example in valset:
    pred = baseline_classifier(review=example.review)
    score = sentiment_metric(example, pred)
    baseline_scores.append(score)
    print(f"Review: {example.review[:50]}...")
    print(f"Expected: {example.sentiment} | Got: {pred.sentiment} | Score: {score:.2f}")

baseline_avg = sum(baseline_scores) / len(baseline_scores)
print(f"\nBaseline average score: {baseline_avg:.3f}")

from dspy.teleprompt import BootstrapFewShot

# Configure the optimizer
optimizer = BootstrapFewShot(
    metric=sentiment_metric,
    max_bootstrapped_demos=4,   # max few-shot examples to add
    max_labeled_demos=4,        # max labeled examples to use
    max_rounds=2,               # optimization rounds
)

# This is where DSPy rewrites the prompts
print("\n=== Running Optimizer ===")
print("This will take a few minutes...")

optimized_classifier = optimizer.compile(
    student=dspy.ChainOfThought(SentimentSignature),
    trainset=trainset,
)

print("\n=== Optimized Performance ===")
optimized_scores = []
for example in valset:
    pred = optimized_classifier(review=example.review)
    score = sentiment_metric(example, pred)
    optimized_scores.append(score)
    print(f"Review: {example.review[:50]}...")
    print(f"Expected: {example.sentiment} | Got: {pred.sentiment} | Score: {score:.2f}")

optimized_avg = sum(optimized_scores) / len(optimized_scores)
print(f"\nOptimized average score: {optimized_avg:.3f}")
print(f"Improvement: +{(optimized_avg - baseline_avg):.3f}")

# Save the optimized program
optimized_classifier.save("optimized_sentiment.json")
print("\nOptimized program saved to optimized_sentiment.json")