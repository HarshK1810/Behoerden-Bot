# Behörden-Bot 🇩🇪

**A bilingual (German / English) question-answering assistant for German bureaucracy, built with Retrieval-Augmented Generation (RAG). It runs fully locally: no data leaves your machine.**
**Live demo:** https://behoerden-bot.streamlit.app

Ask about the Anmeldung, the EU Blue Card, the Opportunity Card, tax IDs, health insurance or Kindergeld, in German or English, and get a short answer with links to the official government pages it came from.

![Demo](docs/demo.gif)

---

## Why I built this

Moving to Germany means dealing with a lot of paperwork, and the official information is spread across many government websites, often only in German. This project answers those questions from official sources only, cites every source, and says "I don't know" instead of guessing fees or deadlines.

## Features

- **Bilingual retrieval:** an English question finds German pages and vice versa (multilingual embeddings)
- **Hybrid search:** vector search (meaning) + BM25 (exact terms like "Steuerklasse III"), merged with reciprocal rank fusion
- **Reranking:** a cross-encoder re-scores the top 20 candidates for precision
- **Grounded answers with citations:** the LLM answers only from retrieved sources and cites them as [1], [2]
- **Runs locally:** open-source models via Ollama and sentence-transformers, so it fits a GDPR-friendly, self-hosted setup
- **Measured:** a 40-question evaluation set comparing three retrieval setups

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion: run once"]
        A["Official pages"] --> B["Scrape<br/>trafilatura"] --> C["Clean + chunk<br/>by heading"] --> D["Embed<br/>bge-m3"] --> E[("Chroma<br/>+ BM25")]
    end
    subgraph Query["Query: per question"]
        Q["Question<br/>DE or EN"] --> H["Hybrid search<br/>vector + BM25"] --> R["Rerank<br/>top 20 to 5"] --> G["Generate<br/>local LLM"] --> ANS["Answer<br/>with citations"]
    end
    E -.-> H
```

## Tech stack

| Part | Tool | Why |
|---|---|---|
| Scraping | requests + trafilatura | Extracts main page text, drops menus and cookie banners |
| Embeddings | `BAAI/bge-m3` | Multilingual: German and English share one vector space |
| Vector store | Chroma | Local, file-based, no server needed |
| Keyword search | rank-bm25 | Catches exact terms, paragraph numbers, form names |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Multilingual and small enough for a laptop |
| LLM | Ollama + `qwen2.5:3b` | Free, local, good German |
| Backend | FastAPI | `/ask` endpoint, automatic API docs |
| Frontend | Streamlit | Chat interface |

## Evaluation

Retrieval was tested on 40 hand-written questions (20 English, 20 German) covering all topics. A question counts as a hit if the correct page (English or German version) is among the top 5 retrieved chunks.

| Mode | hit@1 | hit@5 | MRR |
|---|---|---|---|
| Vector only | **53%** | **86%** | **0.65** |
| Hybrid (vector + BM25) | **44%** | **70%** | **0.53** |
| **Hybrid + reranker** | **67%** | **95%** | **0.78** |

### Improvements during development

| Change | hit@5 |
|---|---|
| First version | 70% |
| Fixed test set (accept both language versions, correct URLs), removed noisy glossary pages, added missing pages | 85% |
| Rewrote vague test questions so each targets one page | 95% |

### Error analysis

The 2 remaining misses are both negation questions:

- "What insurance do I need in Germany besides health insurance?"
- "Welche Versicherungen brauche ich außer der Krankenversicherung?"

Both retrieve the health insurance page instead of the "other insurances" page. The correct pages are in the index, but vector and keyword search both match the mentioned term ("health insurance") rather than the exclusion. A possible fix is rewriting the query with the LLM before retrieval.

## Project structure

```
behoerden-bot/
├── scraper/   sources.py (list of official pages), scrape.py
├── ingest/    chunk.py, index.py, check_chunks.py
├── app/       retriever.py, generator.py, main.py (FastAPI)
├── ui/        streamlit_app.py
├── eval/      questions.jsonl, run_eval.py, find.py
└── data/      generated: raw pages, chunks, vector DB (not in git)
```

## Setup

**Requirements:** Python 3.11+, [Ollama](https://ollama.com), about 8 GB free disk space, 16 GB RAM recommended.

```bash
git clone https://github.com/HarshK1810/behoerden-bot.git
cd behoerden-bot
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows (PowerShell)
# source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
ollama pull qwen2.5:3b
```

**Build the knowledge base** (scrape, chunk, embed):

```bash
python scraper/scrape.py
python ingest/chunk.py
python ingest/index.py
```

Some sites block automated access. Those pages are saved manually from the browser into `data/html/` and listed in `sources.py` with a `file` key; see the comments in `scraper/sources.py`.

**Run the app** (two terminals):

```bash
uvicorn main:app --app-dir app --port 8000     # API, docs at http://localhost:8000/docs
streamlit run ui/streamlit_app.py              # chat at http://localhost:8501
```

**Run the evaluation:**

```bash
python eval/run_eval.py
```

**Low on GPU memory?** In `app/generator.py`, the `num_gpu` option sets how many model layers Ollama puts on the graphics card; `0` runs fully on the CPU.

## Design decisions

- **Chunking by heading with overlap and a context header** ("EU Blue Card > Fees"), so each chunk stays on one topic and still says what it is about.
- **Hybrid search + reranker** instead of vector search alone: BM25 alone struggles with cross-language questions, and the reranker corrects that (see evaluation).
- **Responsible scraping:** robots.txt is respected, requests are rate-limited, and pages behind bot protection are saved manually instead of bypassing it. Bot-check pages and broken encodings are detected and kept out of the index.
- **Small models on purpose:** the reranker and LLM were chosen to fit on a consumer laptop.

## Limitations

- Not legal advice. Information can change; always confirm with the responsible office.
- City-specific information currently covers Berlin only.
- Data is a snapshot from the scraping date and is not updated automatically.
- Negation questions ("besides…", "außer…") retrieve the excluded topic (see error analysis).
- A 3B model sometimes gives incomplete answers; a larger model improves quality at the cost of speed and memory.

## Next steps

- Query rewriting for negation and follow-up questions
- Scheduled re-scraping to keep data current
- City and topic filters
- Docker setup for one-command deployment

## Data sources

All answers are based on official public information from, among others, make-it-in-germany.com, service.berlin.de, bamf.de, bzst.de, arbeitsagentur.de, familienportal.de, rundfunkbeitrag.de and bundesgesundheitsministerium.de.
