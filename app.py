from hashlib import file_digest, sha256
from pathlib import Path

import streamlit as st

from config import DOC_PATH, EMBEDDING_MODEL, MODEL_NAME
from data_handler import ingest_pdf
from llm_services import NO_ANSWER, generate_answer, get_embedding_model, get_llm, get_retriever
from ui_components import display_message
from utils import setup_logging, validate_model_available
from vector_db_manager import create_vector_db


def main():
    setup_logging()
    st.title("UniQuery")
    uploads = st.file_uploader("Upload admissions PDFs", type="pdf", accept_multiple_files=True)
    local_pdf = Path(__file__).with_name(DOC_PATH)
    state = st.session_state
    state.setdefault("chat_history", [])

    if uploads:
        # getbuffer lets us hash the upload without making another copy of its bytes.
        documents_key = tuple((file.name, sha256(file.getbuffer()).hexdigest()) for file in uploads)
    elif local_pdf.is_file():
        with local_pdf.open("rb") as file:
            documents_key = ("local", file_digest(file, "sha256").hexdigest())
        st.caption(f"Using {local_pdf.name}")
    else:
        documents_key = None

    if state.get("documents_key") != documents_key:
        previous = state.pop("database", None)
        state.pop("retriever", None)
        state.pop("llm", None)
        if previous is not None:
            previous.delete_collection()
        state.documents_key = documents_key
        state.chat_history = []

    if documents_key is None:
        st.info("Upload a PDF or place input.pdf next to app.py.")
        return

    if "retriever" not in state:
        try:
            with st.spinner("Reading and indexing PDFs..."):
                documents = []
                if uploads:
                    for file in uploads:
                        documents.extend(ingest_pdf(file, file.name))
                else:
                    documents = ingest_pdf(local_pdf)
                models_available = [
                    validate_model_available(model) for model in (MODEL_NAME, EMBEDDING_MODEL)
                ]
                if not all(models_available):
                    return
                llm = get_llm()
                database = create_vector_db(documents, get_embedding_model())
                state.database = database
                state.llm = llm
                state.retriever = get_retriever(database, llm)
        except Exception as exc:
            if "database" in state:
                state.pop("database").delete_collection()
            state.pop("llm", None)
            st.error(f"Could not index the selected PDFs. {exc}")
            return

    if st.button("Clear Chat"):
        state.chat_history = []

    for message in state.chat_history:
        display_message(message)

    question = (st.chat_input("Ask about university admissions") or "").strip()
    if question:
        user_message = {"role": "user", "content": question}
        state.chat_history.append(user_message)
        display_message(user_message)
        with st.spinner("Searching the PDFs..."):
            try:
                chunks = state.retriever.invoke(question)
                answer = generate_answer(question, chunks, state.llm)
                sources = list(dict.fromkeys(
                    (chunk.metadata["source"], chunk.metadata["page"]) for chunk in chunks
                )) if answer.strip() != NO_ANSWER else []
                reply = {"role": "assistant", "content": answer, "sources": sources}
            except Exception as exc:
                reply = {"role": "assistant", "content": f"Could not answer the question. {exc}"}
        state.chat_history.append(reply)
        display_message(reply)


if __name__ == "__main__":
    main()
