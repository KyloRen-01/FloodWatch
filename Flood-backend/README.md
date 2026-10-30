# Flood-backend: RAG layer

Answers flood questions from the posts that Flood-scraper collected and labeled. Every post is stored in Qdrant
with one vector per modality, so the same questions can be tested under four conditions: the baseline (No RAG) and
RAG in each modality.

| Condition | What the LLM gets |
|---|---|
| `baseline` (No RAG) | the question alone, so it runs once per question, not per modality |
| `rag` `text` | the question and the top-k retrieved posts: caption, source, date and location (NER) |
| `rag` `image` | the same with the photo labels instead: flood presence, severity, road accessibility, description |
| `rag` `multimodal` | the same with both |

All conditions share the same instructions (answer directly, with only what the question asks), model and token
limit. Retrieval returns `TOP_K` posts (5), searched with the chosen modality's vectors. With `--every-post` the
baseline gets every post in each modality's view instead, with no search, so it runs once per modality.

Every condition must always give an answer, from the posts or the model's own knowledge, and never say it doesn't
know (the final Pilot_Final_testing run). `--must-answer` changes who is forced: `--must-answer` alone forces no
condition, so each may say that no post covers the question; `--must-answer baseline text image` exempts multimodal
(Pilot_Final_testing run 2).

## Setup (PowerShell, from `Flood-backend`)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env        # then paste a free API key into .env
```

Without a key, set `LLM_PROVIDER=none` (the default): retrieval and prompts still run, and the answer is a dry-run note.

## Commands

```powershell
.\.venv\Scripts\python.exe -m flood_rag ingest                       # embed the posts into Qdrant (rerun after the data changes)
.\.venv\Scripts\python.exe -m flood_rag ask "May baha ba sa Matina?" --modality image
.\.venv\Scripts\python.exe -m flood_rag ask "May baha ba sa Matina?" --mode baseline   # the question alone
.\.venv\Scripts\python.exe -m flood_rag ask "..." --show-prompt     # also print what the LLM receives
# Pilot_Final_testing, the final run: question-only baseline, every condition must answer
.\.venv\Scripts\python.exe -m flood_rag run results/Pilot_Final_testing/questions_pilot_final_30_with_5_unanswerable.csv --must-answer baseline text image multimodal --out results/Pilot_Final_testing/pilot_final_all_must_answer_run.csv
.\.venv\Scripts\python.exe -m flood_rag run questions.csv --every-post   # the baseline gets every post in each view
.\.venv\Scripts\python.exe -m flood_rag run questions.csv --modalities text --no-baseline
.\.venv\Scripts\python.exe -m flood_rag run questions.csv --models groq gemini:gemini-2.5-flash
```

`--models` compares LLMs: every model answers every question with and without RAG. Name a provider (`groq`,
`gemini`, `ollama`) to use its default model, or `provider:model` for another one; each provider needs its key in
`.env`. Without `--models`, the run uses `LLM_PROVIDER` and `LLM_MODEL` from `.env`.

`run` prints every answer and saves them to `results/run_<time>.csv` (one row per question, model and condition:
answer, whether it had to answer, retrieved posts with scores, the full prompt, time, and your `reference_answer`
for scoring later), plus `<name>_rating.xlsx` for the raters, one tab per condition. With Claude it also prints the
tokens used.
The questions CSV needs a `question` column; `id` and `reference_answer` are optional.

## How it works

- `flood_rag/posts.py` reads the CSV (the gold sample, or a folder such as `../Flood-scraper/data/image_classified`)
  and decides what each modality shows of a post. Only photos the classifier judged valid flood evidence are used.
- `flood_rag/store.py` embeds the posts with sentence-transformers
  (`paraphrase-xlm-r-multilingual-v1`, the same model as the senior project). Text vector: the mean of the post's header (source, date, location) and its caption in 60-word pieces, so long captions are not cut at the model's 128-token limit. Image
  vector: the mean of its photos' vectors. Multimodal vector: the two averaged. Each modality also gets a keyword
  vector (its words minus English, Filipino and Cebuano function words), so place names match exactly.
- Search is hybrid by default: the top posts by meaning (cosine) and by keywords (rare words weigh more) are merged
  by rank (reciprocal rank fusion), and reposts of a story already found are skipped. The printed score is the fusion
  score. `HYBRID=false` in `.env` searches by meaning only, as the senior project did.
- The baseline sees no posts, so it shows what the LLM answers from its own knowledge, and RAG what the retrieved
  posts add. With `--every-post` it reads every post from `DATA_PATH` instead (about 36K input tokens per question on
  the final dataset, against about 2K for RAG). With Claude those posts are prompt-cached, so after the first question
  they cost a tenth of the input price; RAG's few posts are not cached.
- `flood_rag/prompts.py` holds the instructions and the must-answer rule (`MUST_ANSWER`); `flood_rag/llm.py` calls
  Claude or any OpenAI-compatible endpoint (Groq, Gemini, or a local Ollama); `flood_rag/rag.py` answers one question
  under one condition.

Qdrant runs in local mode (files in `qdrant_data/`, no server). To use a server instead, start one with
`docker run -p 6333:6333 qdrant/qdrant`, set `QDRANT_URL=http://localhost:6333` in `.env`, and run `ingest` again.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest
```

They run offline: a word-hashing embedder replaces the sentence model and Qdrant runs in memory.
