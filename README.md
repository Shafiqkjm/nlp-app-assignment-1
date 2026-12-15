# Evidence-Grounded Agentic QA over BITS Pilani Policies

NLP Applications, Assignment 1, Problem Statement 1.

A question-answering agent for BITS Pilani student policies. It routes each question, searches the documents with BM25, dense search (MiniLM + FAISS) and an offence table, checks every claim with an NLI verifier, and asks for clarification or declines when the evidence is not enough. It is compared with a plain LLM and a basic RAG baseline on a fixed 20-question benchmark.

![Architecture](architecture.png)

## Contents

| Path | What it is |
|---|---|
| `NLP_Assignment1_PS1.ipynb` | The full assignment: Tasks 1 to 5 |
| `docs/` | The ten BITS Pilani policy PDFs used as the corpus |
| `app.py` | Optional Streamlit demo that reuses the notebook's code |
| `requirements.txt` | Python packages |

## Running it in the Remote Lab

```bash
git clone https://github.com/Shafiqkjm/nlp-app-assignment-1.git
cd nlp-app-assignment-1
pip install -r requirements.txt
```

Then open `NLP_Assignment1_PS1.ipynb` and run all cells from the top. The notebook finds the PDFs in `docs/` and writes its results to `outputs/`.

The answer-writing model is picked from the free GPU memory: Qwen2.5 7B, 3B, 1.5B or 0.5B (CPU). To force one, set `LLM_MODEL`, for example:

```bash
LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct jupyter lab
```

Models are downloaded from Hugging Face on first use, so the lab needs internet access.

## Optional demo

```bash
streamlit run app.py
```
