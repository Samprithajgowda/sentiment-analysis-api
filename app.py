from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(
    title="Sentiment Analysis API",
    description="Sentiment Analysis using DistilBERT",
    version="1.0"
)

classifier = pipeline(
    "text-classification",
    model="trained_model",
    tokenizer="trained_model"
)

label_map = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive"
}


class Review(BaseModel):
    review: str


@app.get("/")
def home():
    return {
        "message": "Sentiment Analysis API is Running!"
    }


@app.post("/predict")
def predict(review: Review):

    result = classifier(review.review)[0]

    return {
        "review": review.review,
        "sentiment": label_map[result["label"]],
        "confidence": round(result["score"] * 100, 2)
    }