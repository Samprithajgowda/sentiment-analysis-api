# Sentiment Analysis & Review Intelligence

## Overview

This project performs sentiment analysis on customer reviews using the Hugging Face DistilBERT model. It classifies reviews as Positive, Neutral, or Negative. The project also includes a FastAPI REST API, MLflow for experiment tracking, and Docker support.

## Technologies Used

- Python
- Hugging Face Transformers
- DistilBERT
- FastAPI
- MLflow
- Docker
- AWS S3
- AWS Elastic Beanstalk

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train.py
```

Run the API:

```bash
uvicorn app:app --reload
```

Open Swagger UI:

```
http://127.0.0.1:8000/docs
```

## Note

The `trained_model` folder is not included because it exceeds GitHub's file size limit. Run `train.py` to generate it locally.
