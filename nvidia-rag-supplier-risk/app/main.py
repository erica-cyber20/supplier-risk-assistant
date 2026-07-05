import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings

import time
import csv
from datetime import datetime

load_dotenv()
LLM_MODEL = "meta/llama-3.1-8b-instruct"
EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"
LOG_FILE = "observability_log.csv"

st.title("NVIDIA RAG Supplier Risk Assistant")

def log_observability(user_question, response_time, retrieved_chunks, model_used, status, failure_reason=""):
    file_exists = os.path.isfile(LOG_FILE)

    with open(LOG_FILE, mode="a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "user_question",
                "response_time_seconds",
                "retrieved_chunks",
                "model_used",
                "status",
                "failure_reason"
            ])

        writer.writerow([
            datetime.now().isoformat(),
            user_question,
            round(response_time, 2),
            retrieved_chunks,
            model_used,
            status,
            failure_reason
        ])

question = st.text_input("Ask a supplier risk question:")

loader = DirectoryLoader("data", glob="*.txt", loader_cls=TextLoader)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
chunks = splitter.split_documents(docs)

if question:
    start_time = time.time()

    try:
        embeddings = NVIDIAEmbeddings(
            model=EMBEDDING_MODEL,
            model_type="passage",
            nvidia_api_key=os.getenv("NVIDIA_API_KEY"),
        )

        db = FAISS.from_documents(chunks, embeddings)

        results = db.similarity_search(question, k=4)
        context = "\n\n".join([r.page_content for r in results])

        llm = ChatNVIDIA(
            model=LLM_MODEL,
            nvidia_api_key=os.getenv("NVIDIA_API_KEY"),
        )

        prompt = f"""
You are an enterprise AI Solutions Architect assistant.

Rules:
1. Use only the context provided below.
2. Do not use outside knowledge.
3. Do not invent facts, names, dates, numbers, risks, or recommendations.
4. If the answer is not clearly supported by the documents, say:
   "I do not have enough evidence in the uploaded documents."
5. Cite the retrieved evidence by referencing the document content.
6. Separate your answer into:
   - Summary
   - Key Risks
   - Evidence
   - Recommended Actions

Context:
{context}

Question:
{question}
"""

        response = llm.invoke(prompt)
        response_time = time.time() - start_time

        log_observability(
            user_question=question,
            response_time=response_time,
            retrieved_chunks=len(results),
            model_used=LLM_MODEL,
            status="success"
        )

        st.subheader("Answer")
        st.write(response.content)

        st.subheader("Observability")
        st.write(f"Response time: {response_time:.2f} seconds")
        st.write(f"Retrieved chunks: {len(results)}")
        st.write(f"Model used: {LLM_MODEL}")

        st.subheader("Retrieved Evidence")
        for r in results:
            st.write(r.page_content[:500])

    except Exception as e:
        response_time = time.time() - start_time

        log_observability(
            user_question=question,
            response_time=response_time,
            retrieved_chunks=0,
            model_used=LLM_MODEL,
            status="failure",
            failure_reason=str(e)
        )

        st.error("The app ran into an error.")
        st.write(str(e))
