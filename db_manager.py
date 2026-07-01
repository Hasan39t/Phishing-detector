from __future__ import annotations

import streamlit as st
from rag_store import add_vector_entry, delete_vector_entries, get_collection_entries, update_vector_db


def render_db_manager() -> None:
    st.set_page_config(page_title="RAG DB Manager", page_icon="📚", layout="wide")
    st.title("RAG Vector DB Manager")
    st.write("Add, delete, view, or refresh vector database entries for the phishing RAG store.")

    st.header("Current entries")
    entries = get_collection_entries()
    if entries:
        selected = st.multiselect("Select entries to delete", [entry["id"] for entry in entries])
        if st.button("Delete selected entries"):
            if selected:
                deleted = delete_vector_entries(selected)
                st.success(f"Deleted {deleted} entries.")
            else:
                st.warning("Select one or more entries first.")
        for entry in entries:
            with st.expander(f"{entry['id']} | {entry['type']} | {entry['phishing_tactic']}"):
                st.write("**Text**")
                st.write(entry["text"])
                st.write("**Threat indicator**")
                st.write(entry["threat_indicator"])
    else:
        st.info("No entries found in the vector store.")

    st.header("Add new entry")
    with st.form("add_entry"):
        entry_type = st.text_input("Type", value="Email")
        source_text = st.text_area("Source text")
        threat_indicator = st.text_input("Threat indicator")
        phishing_tactic = st.text_input("Phishing tactic")
        added = st.form_submit_button("Add entry")
        if added:
            if source_text.strip():
                success = add_vector_entry(entry_type, source_text.strip(), threat_indicator, phishing_tactic)
                if success:
                    st.success("Entry added to the vector store.")
                else:
                    st.warning("This source text is already present in the vector store.")
            else:
                st.warning("Source text is required.")

    st.header("Refresh from CSV")
    if st.button("Sync CSV into vector store"):
        count = update_vector_db()
        if count:
            st.success(f"Database updated! Added {count} new records.")
        else:
            st.info("Database is already up to date.")

    st.markdown("---")
    st.write("Use the main detection page with `streamlit run app.py`.")


if __name__ == "__main__":
    render_db_manager()
