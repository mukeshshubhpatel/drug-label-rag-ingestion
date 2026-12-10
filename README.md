# Drug-Label RAG Ingestion (Pinecone)

## Summary

**The problem:** LLMs answering medication questions can be confidently wrong. Grounding their answers in official drug labels makes them safer and lets them cite sources.

**What this project does:** It reads FDA drug-label PDFs, splits them into overlapping passages and stores them in a Pinecone vector database. A chatbot can then retrieve the exact label text relevant to a question before answering (retrieval-augmented generation, or RAG).

**Built with:** Python, PyMuPDF, Pinecone (integrated `llama-text-embed-v2` embeddings).

Builds the drug-information knowledge base behind the
[T2DM medication-safety screening tool](https://github.com/mukeshshubhpatel/t2dm-medication-safety-screening).
It reads FDA drug-label PDFs for diabetes and related medications, splits them into
overlapping chunks, and uploads them to a Pinecone index for retrieval-augmented generation
(RAG). Answers can then be grounded in the label text instead of the LLM's memory.

## Pipeline

```
Drug data/*.pdf ──► pdf_processor.py ──► text_splitter.py ──► pinecone_uploader.py ──► Pinecone
   (FDA labels)       (PyMuPDF text)      (1,000-char chunks,     (raw text; Pinecone      index
                                            200-char overlap)       embeds it server-side)
                                                                           │
                                                   search_engine.py ◄──────┘  (semantic search test)
```

| File | Purpose |
| --- | --- |
| `main.py` | Runs the full pipeline, then opens an interactive search prompt |
| `config.py` | Index name, namespace, chunk sizes, embedding model; reads keys from `.env` |
| `pdf_processor.py` | Extracts text page by page from every PDF in the folder (PyMuPDF) |
| `text_splitter.py` | Splits text into overlapping chunks |
| `pinecone_uploader.py` | Batches chunks into Pinecone using integrated embedding (`llama-text-embed-v2`, 1,024 dimensions) |
| `search_engine.py` | Top-k semantic search over the `drug-data` namespace |

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file (never commit it):

```
PINECONE_API_KEY=your-key
PINECONE_INDEX_NAME=pdf-embeddings
PINECONE_HOST=https://your-index-host.pinecone.io
```

Put drug-label PDFs in a folder named `Drug data/`, then run:

```bash
python main.py
```

## Data

The source PDFs are **not included** in this repository. FDA prescribing information is
public and can be downloaded from [DailyMed](https://dailymed.nlm.nih.gov/) or
[Drugs@FDA](https://www.accessdata.fda.gov/scripts/cder/daf/).

## Author

**Mukesh Kumar Patel** — [Portfolio](https://mukeshshubhpatel.github.io/Website/) ·
[LinkedIn](https://www.linkedin.com/in/mukesh-patel-413765154/)
