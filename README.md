# Phishing Detection App

## Run locally

1. Activate the conda environment:
   conda activate clg ```bash
  
   ```
2. Start Ollama and ensure the model is available:
   ```bash
   ollama pull phi4-mini
   ```
3. Run the Streamlit detection page:
   ```bash
   streamlit run app.py
   ```
4. Manage the vector database in a separate page:
   ```bash
   streamlit run db_manager.py
   ```

## Notes
- The app uses a local ChromaDB vector store and a RAG threshold that can be set in the detection UI.
- The database manager page is where you view, add, delete, and sync entries from `RAG/phising_data.csv`.
- The refresh button adds only new rows from the CSV and does not rewrite existing vector records.

## Why a separate manager page?
- The main page is focused on detection only.
- All vector store updates are handled in `db_manager.py` so changes are explicit and isolated.
