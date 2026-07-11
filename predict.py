from transformers import pipeline

# Load the trained model
classifier = pipeline(
    "text-classification",
    model="trained_model",
    tokenizer="trained_model"
)

# Label mapping
label_map = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive"
}

print("Sentiment Analysis")
print("Type 'exit' to quit.\n")

while True:
    review = input("Enter a review: ")

    if review.lower() == "exit":
        break

    result = classifier(review)[0]

    sentiment = label_map[result["label"]]
    confidence = result["score"] * 100

    print(f"\nSentiment : {sentiment}")
    print(f"Confidence: {confidence:.2f}%\n")