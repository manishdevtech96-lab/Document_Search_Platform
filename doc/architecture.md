# System Architecture

## 1. What This Project Does

This system is a backend platform that answers questions using your private PDF documents. It provides exact page citations for every answer and clearly states when the information isn't in your documents instead of guessing.

It exposes a REST API for the OpenWebUI chat interface and can also connect with AI agent tools.

The main design rule: **Giving a confident wrong answer is much worse than admitting we don't know.** We designed every layer to make errors clear and visible.

---

## 2. How a Request Flows

Here is what happens when a user asks a question:

```
User Question ➔ API Key Check ➔ Rate Limit ➔ Safety Check (Input) ➔ RAG Engine
              ➔ Multi-Agent Search & Validation ➔ Safety Check (Output) ➔ Final Answer
```

Every step is tracked in real-time so you can trace how long each part took in the Arize Phoenix dashboard.

---

## 3. Core System Parts

### 3.1 Document Processing (`app/ingestion/`)

When you upload a PDF file, the system processes it in 5 clear steps:

1. **File Check (`loader.py`)**: Checks the file type, cleans the file name safely, and verifies file size.
2. **Parsing (`parser.py`)**: Uses **Docling** to read PDF layouts, tables, and text sections accurately.
3. **Chunking (`chunker.py`)**: Splits the text into small readable sections while preserving page numbers.
4. **Metadata Tagging (`metadata.py`)**: Attaches document details like filename, page number, and section heading to each chunk.
5. **Database Indexing (`indexer.py`)**: Converts chunks into vector embeddings and saves them into PostgreSQL (PGVector).

---

### 3.2 Document Search & Vector Storage (`app/rag/`)

We use LlamaIndex to store and retrieve document sections:

- **`vector_store.py`**: Manages the PostgreSQL database table (`data_document_chunks`).
- **`embeddings.py`**: Connects to the local Ollama embedding model (`nomic-embed-text`) to turn text into vectors.
- **`retriever.py`**: Searches PostgreSQL for text chunks that match the user's question.
- **`reranker.py`**: Ranks the retrieved passages to make sure the most relevant chunks are placed first.

---

### 3.3 AI Agents & Processing Engines (`app/agents/`)

The platform contains 4 smart AI steps to process user queries:

1. **Query Analysis**: Rewrites the user question into a clean search query and fixes spelling typos.
2. **Retrieval**: Searches the PostgreSQL database for matching document passages.
3. **Validation**: Checks if the retrieved passages actually contain enough evidence to answer the question.
4. **Answer Generator**: Writes a clear answer using only the retrieved passages and adds page citations.

**Two Processing Engines:**
- **`deterministic` (Fast Mode - Default)**: Executes vector search and answer generation in 2 to 5 seconds. Supports real-time word streaming in OpenWebUI.
- **`crewai` (Multi-Agent Mode)**: Runs sequential AI agents step-by-step for multi-agent reasoning.

---

### 3.4 Safety & Privacy Guardrails (`app/guardrails/`)

- **Input Guardrails**: Protects against overly long inputs, prompt injection attempts, and sensitive data.
- **Output Guardrails**: Masks private personal data (PII) like SSNs or emails, and ensures that every answer has verified page sources.

---

### 3.5 Monitoring & Tracing (`app/observability/`)

The platform connects to **Arize Phoenix** (`http://localhost:6006`). Every request generates a trace ID so you can see:
- Exactly which text chunks were found
- The exact prompt sent to the LLM
- How many milliseconds each step took

---

## 4. Key Design Choices

1. **Fail Gracefully & Visually**: If a model or database is offline, the system returns a clear HTTP error code immediately rather than returning fake or broken data.
2. **Similarity Score Gate**: Vector search filters out irrelevant chunks using a cosine similarity threshold (default `0.55`).
3. **Typo Tolerance**: The query agent automatically cleans up minor spelling mistakes (e.g. `cretification` ➔ `certification`) so user typos still find the right document sections.

---

## 5. System Limits

- **CPU Latency**: Running local LLMs on CPU hardware is slower than GPU servers. Use `AGENT_ENGINE=deterministic` for fastest performance.
- **Concurrency**: Local Ollama runs one request at a time by default. Additional requests wait in line.
