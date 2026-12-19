
# Electronics Review Analyzer

## 1. Project Description

An AI-powered web application that classifies electronics product reviews into four topics:

- Battery
- Performance
- Screen
- Price

## 2. Target Users

- Electronics customers
- Online retailers
- Product review analysts

## 3. Technologies

- Python
- Streamlit
- Hugging Face Transformers
- PyTorch
- Docker

## 4. AI Model

Model: facebook/bart-large-mnli

Method: Zero-shot text classification.

- Input: An electronics product review.
- Model: BART Large MNLI.
- Output: Predicted topic and confidence score.

## 5. Application Workflow

1. The user enters a product review.
2. The user clicks the Analyze button.
3. The AI model processes the review.
4. The application displays the predicted topic and score.

## 6. Run Locally

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

## 7. Run with Docker

Build the Docker image:

```bash
docker build -t electronics-review-analyzer .
```

Run the container:

```bash
docker run -p 8501:8501 --name electronics-app electronics-review-analyzer
```

Open http://localhost:8501 in your browser.

An internet connection is required for the initial model download.

## 8. Test Results

| Input | Expected | Actual | Score |
|---|---|---|---|
| The battery lasts for two days. | Battery | Battery | 62.82% |
| The phone runs smoothly without any lag. | Performance | Performance | 53.10% |
| The display is bright and colorful. | Screen | Screen | 42.48% |
| This laptop is too expensive. | Price | Price | 78.20% |

Correct predictions: 4/4.

## 9. Limitations

- The application predicts only one topic per review.
- The model may misclassify complex or ambiguous reviews.
- The initial model download requires time and storage.
- The test dataset is small and does not represent overall model accuracy.
