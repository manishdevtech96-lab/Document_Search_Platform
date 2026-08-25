# RAG Evaluation Guide (RAGAs Metrics)

This document explains how we evaluate the accuracy, quality, and performance of our RAG pipeline.

---

## 1. How Evaluation Works

We test the **live backend API** (`POST /api/v1/chat`). Every test question runs through the real search and answer generation pipeline so the score matches what real users experience.

---

## 2. Test Questions Dataset (`evaluation/dataset.json`)

The test set includes **21 questions** created directly from the indexed document (`Swan_Aquatics_Cert_Validation_Workflow.pdf`).

- **Varied Phrasing**: Questions use natural synonyms rather than echoing document words.
- **Unanswerable Questions Included**: 2 questions in the dataset cannot be answered by the document. The system **must refuse** to answer them. Admitting it doesn't know is considered a pass.

---

## 3. Evaluation Metrics

### 3.1 RAGAs Quality Metrics

1. **Faithfulness**: Is the answer completely supported by the retrieved document chunks without making up facts?
2. **Answer Relevancy**: Does the generated answer directly address the user's question?
3. **Context Precision**: Are the top retrieved chunks actually relevant to the question?
4. **Context Recall**: Did the retriever find all the chunks needed to answer the question?

### 3.2 Performance & Reliability Metrics

- **Latency (p50 / p95)**: How fast the system responds in milliseconds.
- **Correct Refusals**: Questions out of scope that were correctly refused.
- **False Refusals**: Answerable questions that were mistakenly refused.
- **Sources Provided**: Percentage of answers that include exact document page citations.

---

## 4. How to Run Evaluation

Run the evaluation script from your terminal:

```bash
# Set your API key
export DOCUMENT_SEARCH_API_KEY=dev-local-key-please-change

# Run evaluation on 5 questions (Quick Test)
python -m evaluation.evaluate --limit 5

# Run full evaluation suite
python -m evaluation.evaluate
```

Results are automatically saved into human-readable Markdown and JSON files in `evaluation/results/`.

---

## 5. Similarity Threshold Tuning

Run the threshold tuner to find the optimal cutoff for vector similarity:

```bash
python -m evaluation.tune_threshold
```

- **Recommended Threshold**: `0.55` – `0.60`
- **Why**: Keeps noise near zero while maintaining high document recall.
