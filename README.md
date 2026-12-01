# FloodWatch Davao

FloodWatch Davao is a thesis project that uses public Facebook posts to answer questions about floods in the Davao Region, Philippines. It collects flood-related posts and their photos, labels each post with when and where the flood happened and how severe it looks in the photos, and uses retrieval-augmented generation (RAG) to answer flood questions from those posts in a chat app.

The thesis compares how well a large language model (LLM) answers local flood questions under four conditions:

| Condition | What the LLM receives |
|---|---|
| Baseline (no RAG) | The question alone |
| RAG, text | The question and the most relevant posts: caption, source, date and location |
| RAG, image | The same posts described by their photo labels: flood presence, severity, road accessibility and a description |
| RAG, multimodal | Both the text and the photo labels |

## How it works

The project has three parts.

### 1. Data collection and labeling (`Flood-scraper`)

- **Scraping:** Selenium drives Chrome to collect public flood-related Facebook posts from pages, hashtags and searches. A post is kept only if its caption mentions flooding and a place name, and its full-size photos are downloaded.
- **Cleaning:** captions are cleaned and duplicate posts are removed.
- **Date and location extraction:** multilingual XLM-RoBERTa named-entity recognition (NER) models find each post's event date/time and location. They are supported by rule-based date parsing for English, Filipino and Cebuano, and by matching places against Davao Region reference tables (region, province, city/municipality and barangay).
- **Flood image classification:** Claude Opus 5.5 examines each photo against a written rubric: whether it is valid flood evidence, whether there is flooding, how high the water reaches and whether roads are blocked. Rubric rules turn these observations into a severity level and road accessibility for each photo, and an overall severity for each post.
- **Human evaluation:** gold samples and rating workbooks let human raters check the labels, with Krippendorff's alpha measuring how well the raters agree.
- **Reproducibility:** no stage changes its inputs, and each records SHA-256 checksums of what it read and wrote, so every result can be traced and reproduced.

### 2. Retrieval-augmented generation (`Flood-backend`)

- **Vector store:** every labeled post is stored in Qdrant with one vector per modality: text, image (photo labels) and multimodal (both). Each modality also has a keyword vector, so place names match exactly.
- **Hybrid search:** the five most relevant posts are found by combining meaning-based search over multilingual sentence embeddings with keyword search, merged by reciprocal rank fusion. Reposts of a story already found are skipped.
- **Answering and evaluation:** the LLM answers every question under all four conditions, and the answers are saved with rating sheets for human raters.
- **Multiple LLMs:** works with Claude, Gemini, Groq and local models through Ollama, so different models can be compared on the same questions.
- **Chat API:** serves answers to the chat app, together with the posts each answer cites.

### 3. Chat app (`Flood-frontend`)

- A Flutter chat app: ask a flood question and get an answer from multimodal RAG (captions, dates, places and photo labels), along with the posts it was based on.
- Runs in the browser (Chrome, Edge) or as a Windows desktop app, with light and dark themes that follow the system.

## Technologies used

| Area | Technologies |
|---|---|
| Languages | Python, Dart |
| Web scraping | Selenium, Google Chrome |
| Named-entity recognition | XLM-RoBERTa models from Hugging Face (`programmersilvanus/ner-xlmr`, `Davlan/xlm-roberta-base-ner-hrl`), rule-based date parsing |
| Image classification | Claude Opus 5.5 (Anthropic API), with a custom rubric, structured JSON answers and prompt caching |
| Embeddings | sentence-transformers (`paraphrase-xlm-r-multilingual-v1`) |
| Vector database | Qdrant |
| Retrieval | Hybrid search (cosine similarity and keyword vectors) with reciprocal rank fusion |
| LLM providers | Claude (Anthropic API); Gemini, Groq and Ollama through OpenAI-compatible APIs |
| Frontend | Flutter (web and Windows desktop) |
| Data storage | CSV, SQLite, JSON |
| Evaluation | Excel rating workbooks, Krippendorff's alpha |
| Testing | Python `unittest`, run offline with mocked Selenium, models and an in-memory Qdrant; Flutter tests with a mocked HTTP client |
