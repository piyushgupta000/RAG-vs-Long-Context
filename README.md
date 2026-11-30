# RAG vs. Long-Context Foundation Models

**Statistical Machine Learning: Project Milestone 3**
Divyansh Rana (S26CSEAIU0156), Bennett University

A Streamlit app that answers questions about a PDF in two ways and compares them:

- **RAG (Retrieval-Augmented Generation):** split the PDF into 150-word chunks, build TF-IDF vectors, retrieve the top-3 chunks by cosine similarity, and send only those to Gemini.
- **Long context:** send the whole PDF text to Gemini.

Both use the same model (`gemini-3.5-flash-lite`) and the same prompt.

## Results (5 questions, 2,122-word PDF)

| Method | Accuracy | Avg time | Avg input tokens |
|---|---|---|---|
| RAG (top-3) | 100% | 0.97 s | 505 |
| Long context | 100% | 0.97 s | 2,768 |

RAG was just as accurate but used about **5.5x fewer input tokens** (lower API cost).
Both passed a needle-in-a-haystack test (Q4) and a hallucination test (Q5).

![Live comparison](screenshots/live_comparison.png)
![Evaluation](screenshots/evaluation_results.png)

## Repository contents

| Path | What it is |
|---|---|
| `app.py` | Full app: PDF reading, chunking, TF-IDF retrieval, Gemini calls, evaluation tab |
| `requirements.txt` | Python libraries |
| `data/OS_Notes_for_RAG_Test.pdf` | Test document (Operating Systems notes, 5 pages) |
| `data/eval_questions.txt` | The 5 evaluation questions |
| `results/` | Evaluation results (per question and summary) |
| `screenshots/` | App screenshots |

## How to run

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

1. Get a free API key from https://aistudio.google.com/apikey
2. Paste the key in the sidebar and upload `data/OS_Notes_for_RAG_Test.pdf`
3. **Ask a question** tab: compare both answers live
4. **Evaluation** tab: paste the questions from `data/eval_questions.txt`, click **Run evaluation**, tick the correct answers

## Tech stack
Python, Streamlit, scikit-learn, pypdf, pandas, Google Gemini API (google-genai)
