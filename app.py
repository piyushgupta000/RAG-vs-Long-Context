# RAG vs Long-Context Foundation Models
# Run:  python -m streamlit run app.py

import time
import pandas as pd
import streamlit as st
from google import genai
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="RAG vs Long-Context", layout="wide")
st.title("RAG vs Long-Context")

# ---------- Sidebar: API key + PDF ----------
api_key = st.sidebar.text_input("Gemini API key", type="password")
model = st.sidebar.text_input("Model name", "gemini-3.5-flash-lite")
pdfs = st.sidebar.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)
top_k = st.sidebar.slider("RAG: number of chunks (top-k)", 1, 10, 3)

if not api_key or not pdfs:
    st.info("Enter your Gemini API key and upload a PDF in the sidebar.")
    st.stop()

client = genai.Client(api_key=api_key)

# ---------- Step 1: Extract text from PDF ----------
full_text = ""
for pdf in pdfs:
    for page in PdfReader(pdf).pages:
        full_text += (page.extract_text() or "") + "\n"

# ---------- Step 2: Split text into 150-word chunks ----------
words = full_text.split()
chunks = [" ".join(words[i:i + 150]) for i in range(0, len(words), 150)]

# ---------- Step 3: TF-IDF vectors for every chunk ----------
vectorizer = TfidfVectorizer(stop_words="english")
chunk_vectors = vectorizer.fit_transform(chunks)

st.write(f"PDF loaded: **{len(words)} words**, **{len(chunks)} chunks**")


def ask_gemini(context, question):
    prompt = f"""Answer the question using only this context.
If the answer is not in the context, say "Not found".

CONTEXT:
{context}

QUESTION: {question}"""
    # Retry up to 5 times if the API is busy
    for attempt in range(5):
        try:
            start = time.time()
            response = client.models.generate_content(model=model, contents=prompt)
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(15)
    seconds = round(time.time() - start, 2)
    tokens = response.usage_metadata.prompt_token_count
    return response.text, seconds, tokens


def rag_answer(question):
    # Vectorize the question and pick the most similar chunks
    q_vector = vectorizer.transform([question])
    scores = cosine_similarity(q_vector, chunk_vectors)[0]
    best = scores.argsort()[::-1][:top_k]
    context = "\n\n".join(chunks[i] for i in best)
    answer, seconds, tokens = ask_gemini(context, question)
    return answer, seconds, tokens, [chunks[i] for i in best]


def long_context_answer(question):
    # Send the whole document
    return ask_gemini(full_text, question)


tab1, tab2 = st.tabs(["Ask a question", "Evaluation"])

# ---------- Tab 1: Live demo ----------
with tab1:
    question = st.text_input("Type your question")
    if st.button("Compare") and question:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("RAG")
            ans, sec, tok, used = rag_answer(question)
            st.write(ans)
            st.metric("Time (sec)", sec)
            st.metric("Input tokens", tok)
            with st.expander("Retrieved chunks"):
                for c in used:
                    st.caption(c[:400] + "...")

        with col2:
            st.subheader("Long-Context")
            ans2, sec2, tok2 = long_context_answer(question)
            st.write(ans2)
            st.metric("Time (sec)", sec2)
            st.metric("Input tokens", tok2)

# ---------- Tab 2: Evaluation ----------
with tab2:
    qs = st.text_area("One question per line (5-10 questions)")
    if st.button("Run evaluation") and qs.strip():
        rows = []
        for q in [x for x in qs.split("\n") if x.strip()]:
            a1, s1, t1, _ = rag_answer(q)
            time.sleep(3)  # free API rate limit
            a2, s2, t2 = long_context_answer(q)
            time.sleep(3)
            rows.append({"Question": q,
                         "RAG answer": a1, "RAG time": s1, "RAG tokens": t1, "RAG correct": False,
                         "LC answer": a2, "LC time": s2, "LC tokens": t2, "LC correct": False})
        st.session_state["results"] = pd.DataFrame(rows)

    if "results" in st.session_state:
        st.write("Read each answer and tick **correct** if it is right:")
        df = st.data_editor(st.session_state["results"], use_container_width=True)

        summary = pd.DataFrame({
            "Accuracy %": [df["RAG correct"].mean() * 100, df["LC correct"].mean() * 100],
            "Avg time (sec)": [df["RAG time"].mean(), df["LC time"].mean()],
            "Avg tokens": [df["RAG tokens"].mean(), df["LC tokens"].mean()],
        }, index=["RAG", "Long-Context"]).round(2)

        st.subheader("Result")
        st.dataframe(summary)
        c1, c2, c3 = st.columns(3)
        c1.bar_chart(summary["Accuracy %"])
        c2.bar_chart(summary["Avg time (sec)"])
        c3.bar_chart(summary["Avg tokens"])
        st.download_button("Download results CSV", df.to_csv(index=False), "results.csv")
