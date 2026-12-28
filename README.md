# Resume–JD Copilot

A retrieval-augmented app that scores how well a résumé fits a job description and suggests edits **using only what is already in the résumé**.

Solo course project (MSBA 6511, Generative AI, University of Minnesota, June 2026). It is a proof of concept, not a hosted product.

## Why

A general chatbot asked to tailor a résumé will happily add skills the candidate does not have. This app retrieves evidence from the résumé first, asks the model to cite it, and then checks the output with plain rules.

## How it works

```mermaid
flowchart LR
  A[Résumé PDF or TXT] --> B[Chunk and embed] --> C[(FAISS)]
  D[Job description] --> E[1. Summarize the job]
  C --> F[2. Score fit 0-100 with citations]
  E --> F --> G[3. Suggest edits]
  C --> G --> H[Rule-based guardrails] --> I[You decide what to change]
```

| File | What it does |
|---|---|
| `app.py` | Streamlit interface |
| `src/document_processor.py` | Extracts and chunks the résumé |
| `src/embedding_indexer.py` | Azure OpenAI embeddings and FAISS retrieval |
| `src/rag_chain.py` | Three structured-JSON model calls |
| `src/guardrails.py` | Checks citations, score range and unsupported keywords |

## Run it

You need an Azure OpenAI chat deployment and an embedding deployment.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # then fill in your own values
streamlit run app.py
```

Try it with `data/resume_sample.txt` (a fictional résumé) and one of the sample job descriptions in `data/`.

The guardrail tests need no API key:

```bash
pip install pytest
python -m pytest -q
```

## Design choices

- **Retrieval instead of fine-tuning.** The main risk is invented experience, not writing style, and there was no labeled set of good résumé edits.
- **Advice only.** The app never edits or submits a résumé.
- **Checks outside the model.** Citation and keyword checks are ordinary Python, so they behave the same way every time.

## Known limits

- The match score is a guide. It has not been calibrated against human reviewers.
- The keyword check covers a short fixed list, so it cannot catch every unsupported claim.
- The planned pilot with 10–20 students has not been run, so there are no measured time savings yet.
