import torch
from transformers import pipeline

CATEGORIES = ["Battery", "Performance", "Screen", "Price"]
THRESHOLDS = [0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
TEMPLATE = "This review mentions {}."

# Validation examples: use only these to select a threshold.
VALIDATION = [
    ("I only need to recharge the tablet every third day.", ["Battery"]),
    ("The charge drops from full to empty in three hours.", ["Battery"]),
    ("Applications launch instantly on this laptop.", ["Performance"]),
    ("Switching between tabs feels sluggish.", ["Performance"]),
    ("Text is hard to read outdoors because of the dim display.", ["Screen"]),
    ("Colors appear accurate even at an angle.", ["Screen"]),
    ("This tablet costs much more than similar devices.", ["Price"]),
    ("It is a bargain for a student on a budget.", ["Price"]),
    ("Gaming is smooth, although I need to recharge frequently.", ["Battery", "Performance"]),
    ("The display is sharp, but the charge barely lasts an afternoon.", ["Screen", "Battery"]),
    ("An affordable tablet with a battery that lasts through class.", ["Price", "Battery"]),
    ("The device multitasks easily and the display is crisp.", ["Performance", "Screen"]),
    ("It opens apps quickly without costing a fortune.", ["Performance", "Price"]),
    ("The display is vibrant, but the device is overpriced.", ["Screen", "Price"]),
    ("The laptop is fast and cheap, but I charge it every evening.", ["Performance", "Price", "Battery"]),
    ("The display is vivid, apps launch instantly, and the device is affordable.", ["Screen", "Performance", "Price"]),
    ("It has a sharp display, rapid app launches, long battery life, and a reasonable price.", CATEGORIES.copy()),
    ("The store staff were friendly.", []),
    ("The parcel arrived in excellent condition.", []),
    ("I prefer the blue version of this phone.", []),
]

# Held-out examples: do not use these to pick or adjust the threshold.
TEST = [
    ("I can use the device for a full workday without plugging it in.", ["Battery"]),
    ("It loses charge even when I barely use it.", ["Battery"]),
    ("The tablet freezes when I open several apps.", ["Performance"]),
    ("Moving between applications is effortless.", ["Performance"]),
    ("The display has poor contrast in sunlight.", ["Screen"]),
    ("Images on this monitor look incredibly sharp.", ["Screen"]),
    ("The cost is well within my budget.", ["Price"]),
    ("I would buy it if it were a little cheaper.", ["Price"]),
    ("It recharges quickly, yet apps frequently freeze.", ["Battery", "Performance"]),
    ("I like the clear display and the long time between charges.", ["Screen", "Battery"]),
    ("It costs very little and holds a charge for hours.", ["Price", "Battery"]),
    ("The display looks excellent, and games run without stuttering.", ["Screen", "Performance"]),
    ("It is expensive despite its fast processor.", ["Price", "Performance"]),
    ("The display is dull for such an expensive device.", ["Screen", "Price"]),
    ("The device is responsive, lasts all day on one charge, and has a vivid display.", ["Performance", "Battery", "Screen"]),
    ("It is reasonably priced, handles games smoothly, has a clear display, and charges quickly.", CATEGORIES.copy()),
    ("The seller replied to my message immediately.", []),
    ("The box included a protective case.", []),
    ("I bought this as a birthday present.", []),
    ("Delivery took three days.", []),
]


def get_scores(classifier, review):
    # Same NLI scoring as the current Streamlit multi-label mode.
    scores = {}
    model = classifier.model
    tokenizer = classifier.tokenizer
    for label in CATEGORIES:
        inputs = tokenizer(
            review,
            TEMPLATE.format(label),
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(model.device)

        with torch.inference_mode():
            logits = model(**inputs).logits

        entailment_id = model.config.label2id["entailment"]
        scores[label] = torch.softmax(logits, dim=1)[0, entailment_id].item()
    return scores


def collect_scores(classifier, dataset, name):
    rows = []
    for i, (review, expected) in enumerate(dataset, 1):
        print(f"{name}: {i}/{len(dataset)}", flush=True)
        rows.append((review, set(expected), get_scores(classifier, review)))
    return rows


def evaluate(rows, threshold, show_details=False):
    correct = tp = fp = fn = 0
    for review, expected, scores in rows:
        predicted = {label for label, score in scores.items() if score >= threshold}
        match = expected == predicted
        correct += int(match)
        tp += len(expected & predicted)
        fp += len(predicted - expected)
        fn += len(expected - predicted)

        if show_details:
            print(f"\nReview: {review}")
            print("Expected:", ", ".join(sorted(expected)) or "None")
            print("Actual:  ", ", ".join(sorted(predicted)) or "None")
            print("Scores:  ", ", ".join(f"{k}: {v:.2%}" for k, v in scores.items()))
            print("Result:  ", "PASS" if match else "FAIL")

    exact = correct / len(rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return exact, precision, recall, f1


def main():
    print("Loading BART-large-MNLI...", flush=True)
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    classifier.model.eval()

    validation_rows = collect_scores(classifier, VALIDATION, "Validation")
    print("\nVALIDATION RESULTS")
    print("Threshold   Exact match   Precision   Recall   Micro-F1")
    results = {}
    for threshold in THRESHOLDS:
        metrics = evaluate(validation_rows, threshold)
        results[threshold] = metrics
        print(f"{threshold:9.2f}   {metrics[0]:11.1%}   {metrics[1]:9.1%}   {metrics[2]:6.1%}   {metrics[3]:8.1%}")

    # Prioritize exact match, then F1, then the higher threshold for ties.
    best = max(THRESHOLDS, key=lambda t: (results[t][0], results[t][3], t))
    print(f"\nSelected threshold (validation only): {best:.2f}")

    test_rows = collect_scores(classifier, TEST, "Held-out test")
    print("\nHELD-OUT TEST DETAILS")
    exact, precision, recall, f1 = evaluate(test_rows, best, show_details=True)

    print("\nFINAL TEST RESULTS")
    print(f"Test cases: {len(test_rows)}")
    print(f"Selected threshold: {best:.2f}")
    print(f"Exact-match accuracy: {exact:.1%}")
    print(f"Micro-precision: {precision:.1%}")
    print(f"Micro-recall: {recall:.1%}")
    print(f"Micro-F1: {f1:.1%}")
    print("\nThese are manually labeled, synthetic examples, not a real-world benchmark.")
    print("Do not adjust the threshold using the held-out test results.")


if __name__ == "__main__":
    main()
