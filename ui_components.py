import streamlit as st


def display_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        sources = message.get("sources", [])
        if sources:
            with st.expander("Retrieved sources"):
                for source, page in sources:
                    st.text(f"{source} (PDF page {page})")
