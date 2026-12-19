
from transformers import pipeline

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

print("AI model loaded successfully!")

review = "This laptop is too expensive."

categories = ["Battery", "Performance", "Screen", "Price"]

result = classifier(review, candidate_labels=categories)

print("Topic:", result["labels"][0])
print(f"Score: {result['scores'][0]:.2%}")