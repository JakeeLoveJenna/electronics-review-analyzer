# Electronics Review Analyzer

## Project Introduction

Electronics Review Analyzer is an AI-powered web application that
classifies electronics product reviews into different topics using
Zero-shot Classification.

The application runs locally using the BART-large-MNLI model
without requiring an external inference API.

## Group 2

- Nguyễn Quý Cường - 26520224
- Trần Xuân Bách - 26520129
- Phan Vĩnh Hoàng - 26520598
- Nguyễn Phi Long - 26521141

## Classification Categories

- Battery
- Performance
- Screen
- Price

## Features

- Single-label Classification
- Multi-label Classification
- Adjustable Classification Threshold
- Classification Score Visualization
- Local AI Inference
- Automated Model Testing
- Docker Deployment
- Input Validation
- Threshold-based rejection in both classification modes
- Detection of potentially irrelevant reviews

## Technologies Used

- Python
- Streamlit
- Hugging Face Transformers
- PyTorch
- BART-large-MNLI
- Docker
- GitHub

## Data Sources

The application uses the pre-trained model
`facebook/bart-large-mnli` from Hugging Face.

The model was fine-tuned on the MultiNLI dataset.
No additional model training is required.

Model source:
https://huggingface.co/facebook/bart-large-mnli

## Input and Output

Input:

"The battery lasts all day, but the screen is too dark."

Expected output:

- Battery
- Screen

The application also displays the classification score
for each topic.

## How It Works

1. Receive an electronics product review.
2. Convert the input into tokens.
3. Generate hypotheses for each category.
4. Evaluate the hypotheses using BART-large-MNLI.
5. Calculate classification scores.
6. Return the highest-scoring topic in single-label mode,
   or filter topics using the threshold in multi-label mode.

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

Open:

http://localhost:8501

## Docker Deployment

Build the Docker image:

```bash
docker build -f dockerfile -t electronics-review-analyzer:v2 .
```

Run the Docker container:

```bash
docker run --rm -p 8501:8501 electronics-review-analyzer:v2
```

The model may require an internet connection to download
its files during the first run.

## Model Evaluation

The project uses 40 manually labeled synthetic review samples:

- 20 validation samples for threshold selection.
- 20 held-out test samples for evaluation.

Run automated testing:

```bash
python test_model.py
```

### Test Results

| Metric | Result |
|---|---:|
| Selected Threshold | 0.70 |
| Exact-match Accuracy | 60.0% |
| Micro-Precision | 87.5% |
| Micro-Recall | 77.8% |
| Micro-F1 Score | 82.4% |

These results apply only to the custom evaluation dataset
and do not represent performance on all real-world reviews.

## Future Improvements

- Expand the evaluation dataset.
- Improve multi-label classification performance.
- Support more review categories.
- Support reviews in multiple languages.

## Course Information

SE005 - Introduction to Software Engineering