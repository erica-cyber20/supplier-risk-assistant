# Supplier Risk Assistant Architecture

## Architecture Diagram

![Supplier Risk Assistant Architecture](docs/supplier_risk_architecture.png)

---

## End-to-End Flow

```text
User
  ↓
Streamlit UI
  ↓
RAG Orchestrator
  ↓
FAISS Vector Store
  ↓
NVIDIA Embedding Model
  ↓
NVIDIA NIM LLM
  ↓
Answer with Evidence
```

---

## Components

### User
- Submits supplier risk questions.

### Streamlit UI
- Accepts user input.
- Displays answers and retrieved evidence.

### RAG Orchestrator
- Loads documents.
- Splits text into chunks.
- Builds context.
- Applies guardrails.

### Vector Store (FAISS)
- Stores document embeddings.
- Retrieves top-k chunks.

### NVIDIA Embedding Model
- Converts text into vector embeddings.

Model:

```python
nvidia/nv-embedqa-e5-v5
```

### NVIDIA NIM LLM

Model:

```python
meta/llama-3.1-8b-instruct
```

Generates grounded responses.

### Answer with Evidence
Returns:

- Summary
- Key Risks
- Evidence
- Recommended Actions

---

## Supporting Components

### Document Repository
Source:

```text
/data/*.txt
```

Contains:

- Delivery Performance
- Financial Summary
- Supplier Contracts
- Supplier News
- Vendor Security Review

### Guardrails

- Use only retrieved context.
- Do not invent facts.
- No external knowledge.
- Cite evidence.

### Observability

Logs:

- Response time
- Retrieved chunk count
- User question
- Model used
- Success/failure

Stored in:

```text
observability_log.csv
```

### Error Handling

- Exception capture
- Failure logging
- User-friendly messages

