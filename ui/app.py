import streamlit as st
import requests
import os

# Backend API URL (default: localhost:8000)
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Study Assistant", page_icon="📚")
st.title("📚 RAG Study Assistant (Gemini)")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar settings
with st.sidebar:
    top_k = st.number_input("Top K", 1, 10, 4)
    st.markdown("### Ingest Files (upload then press Ingest)")
    files = st.file_uploader("Upload PDFs/TXT", accept_multiple_files=True, type=["pdf", "txt", "md"])

    if st.button("Ingest") and files:
        files_payload = [("files", (f.name, f.getvalue(), f.type)) for f in files]
        try:
            r = requests.post(f"{API_URL}/ingest", files=files_payload, timeout=120)
            r.raise_for_status()  # raise error if HTTP != 200
            data = r.json()
            st.success(f"Ingested: {data.get('files', [])}")
        except Exception as e:
            st.error(f"Failed to ingest files: {e}")

# Display previous messages
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# User input → backend query
if prompt := st.chat_input("Ask a question about your docs"):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                r = requests.post(
                    f"{API_URL}/query",
                    json={"query": prompt, "top_k": int(top_k)},
                    timeout=120,
                )
                r.raise_for_status()
                try:
                    data = r.json()
                except requests.exceptions.JSONDecodeError:
                    st.error(f"Backend did not return JSON. Response:\n\n{r.text}")
                    data = {"answer": "Error: could not decode backend response.", "sources": []}

                answer = data.get("answer", "(no answer)")
                sources = data.get("sources", [])

                st.markdown(answer)
                if sources:
                    st.markdown("**Sources**:")
                    for s in sources:
                        meta = s.get("metadata", {})
                        st.caption(str(meta))

            except Exception as e:
                st.error(f"Query failed: {e}")
                answer = "Error: query failed."
            
    st.session_state.messages.append({"role": "assistant", "content": answer})
