# Phishing Detection Workflow

## What happens when text is submitted

1. User pastes suspicious text into `app.py`.
2. The main detector extracts obvious artifacts:
   - URLs
   - email addresses
   - common phishing signals like `urgent`, `verify`, `password`, `invoice`.
3. The text is sent to the LangGraph workflow:
   - `extract_data`
   - `rag_retrieval`
   - `llm_analysis`
   - `format_output`

## Agentic flow

```
User input
     |
     v
[extract_data] --> gather URLs / emails / signals
     |
     v
[rag_retrieval] --> search ChromaDB
     |
     |-- if top similarity >= threshold --> attach RAG context
     |-- else --> no RAG context
     v
[llm_analysis] --> call Phi-4-mini with dynamic prompt
     |
     v
[format_output] --> parse verdict + reasoning
     |
     v
Result back to UI
```

## What the DB manager does

- `db_manager.py` is the only place you should add/delete vector entries.
- `Sync CSV into vector store` reads `RAG/phising_data.csv` and adds rows not already present.
- Each new entry is assigned a unique ID before insertion.

## Why CSV refresh might have failed

- The previous implementation attempted to include unsupported `ids` in `collection.get()`.
- The fix now reads the full record from ChromaDB and compares texts before adding new ones.

## Simple summary

- **Main page:** detection only.
- **DB page:** vector store maintenance only.
- **RAG search:** only returns context when the top similarity is above the threshold.
- **Phi-4-mini:** always sees the current user input, extracted metadata, and optional RAG context.
