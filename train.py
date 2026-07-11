import mlflow
import pandas as pd
import numpy as np
import evaluate

from sklearn.model_selection import train_test_split
from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

# =====================================
# MLflow Experiment
# =====================================

mlflow.set_experiment("Sentiment Analysis")

# =====================================
# Load Dataset
# =====================================

df = pd.read_csv("data/test.csv")

df = df[["text", "sentiment"]]
df = df.dropna()

label_map = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

df["label"] = df["sentiment"].map(label_map)
df = df[["text", "label"]]

print(df.head())
print("\nDataset Shape:", df.shape)

print("\nLabel Counts:")
print(df["label"].value_counts())

# =====================================
# Train / Validation Split
# =====================================

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print("\nTraining Samples:", len(train_df))
print("Validation Samples:", len(val_df))

# =====================================
# Convert to HuggingFace Dataset
# =====================================

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

# =====================================
# Tokenizer
# =====================================

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)

train_dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"]
)

val_dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "label"]
)

print("\nTokenization completed successfully!")

# =====================================
# Load Model
# =====================================

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3
)

print("Model loaded successfully!")

# =====================================
# Metrics
# =====================================

accuracy = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)

    return accuracy.compute(
        predictions=predictions,
        references=labels
    )

# =====================================
# Training Arguments
# =====================================

training_args = TrainingArguments(
    output_dir="results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="logs",
    load_best_model_at_end=True,
)

# =====================================
# Trainer
# =====================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

# =====================================
# MLflow Training
# =====================================

with mlflow.start_run():

    mlflow.log_param("model", "distilbert-base-uncased")
    mlflow.log_param("epochs", 3)
    mlflow.log_param("learning_rate", 2e-5)
    mlflow.log_param("batch_size", 8)

    print("\nTraining Started...")

    trainer.train()

    results = trainer.evaluate()

    print(results)

    mlflow.log_metric("accuracy", results["eval_accuracy"])
    mlflow.log_metric("loss", results["eval_loss"])

    model.save_pretrained("trained_model")
    tokenizer.save_pretrained("trained_model")

    # Log the saved Hugging Face model folder
    mlflow.log_artifacts(
        "trained_model",
        artifact_path="distilbert_model"
    )

    print("\nModel saved successfully!")