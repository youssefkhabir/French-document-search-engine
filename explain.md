# Project explanation — Moteur de recherche documentaire intelligent

A French search engine for documents, built for the TALN course. This file explains the
project from start to finish: the goal, the data, the cleaning, the approach, the pipeline
step by step, the important code and where it is, and the results.

More detail is in `docs/phase0_review.md` to `docs/phase5_review.md` (one per phase) and
in `docs/plan_addendum.md` (decisions that changed the original plan).

---

## 1. Project objective

**Problem.** A plain keyword search only finds a document when it uses the same words as
the query. People write differently from documents: a student asks *"comment on trouve la
surface d'un triangle"* while the course page says *"calculer l'aire d'un triangle"*. A
keyword search misses that page.

**Goal.** Build a search engine that finds the relevant documents **even when the query
and the document use different words**, with typos, and across several file formats
(PDF, DOCX, HTML, TXT, CSV).

**How.** Combine two families of methods seen in the course:

- **Lexical search** (TF-IDF, BM25): matches the exact words, after lemmatization. Precise
  on exact terms, names and codes.
- **Semantic search** (transformer embeddings, BGE-M3): matches the meaning. Handles
  synonyms, paraphrases and typos.

Then **fuse** the two rankings, optionally **rerank** the best candidates with a
cross-encoder, and **measure** every variant with standard metrics (Recall@10, MRR@10,
nDCG@10) on real questions.

**Constraints.**
- Everything runs **locally and offline** (models stored in `models/hub/`).
- One Streamlit page (`app.py`) for the demo, in French.
- The page and the evaluation call **the same function** (`search.engine.search`), so the
  system shown is exactly the system measured.

---

## 2. Project structure

```
MLP project/
├── app.py                  Streamlit search page (the demo)
├── search/                 The engine (all the NLP code)
│   ├── config.py           All settings: paths, model names, α, chunk size, top-k…
│   ├── extract.py          Read PDF / DOCX / HTML / TXT / CSV into raw text
│   ├── clean.py            Regex cleaning, header/footer removal
│   ├── chunk.py            Sentence splitter and chunker (~250 words, 40 overlap)
│   ├── lexical.py          spaCy lemmas + stopwords, TF-IDF (S1), BM25 (S2), snippets
│   ├── semantic.py         BGE-M3 embeddings and cosine search (S3)
│   ├── fusion.py           Weighted min-max fusion and RRF (S4)
│   ├── rerank.py           Cross-encoder reranker (S5)
│   ├── spelling.py         Typo correction with Levenshtein distance
│   ├── wordnet_expand.py   Optional: French WordNet synonyms, Wu–Palmer
│   ├── word2vec.py         Optional: averaged word2vec (S6)
│   └── engine.py           Ties everything: ingest, build_index, load_index, search
├── scripts/
│   ├── fetch_alloprof.py   Download the Alloprof corpus and questions
│   ├── build_index.py      Build the index from data/corpus/ into index/
│   ├── download_models.py  Download BGE-M3, reranker, spaCy model for offline use
│   ├── check_env.py        Check that everything works offline
│   └── bench_embeddings.py Phase 0 benchmark: BGE-M3 vs e5-small, GPU vs CPU
├── eval/
│   ├── metrics.py          Recall@k, MRR@k, nDCG@k written by hand
│   ├── run_eval.py         Runs systems S1–S6 on the questions
│   ├── significance.py     Paired bootstrap and Wilcoxon tests
│   ├── ablations.py        Stopwords / lemmas / title prefix ablations
│   └── queries.json, qrels.csv   Team corpus questions (templates for now)
├── tests/                  111 pytest tests + a small fixture corpus (CVs, job offers…)
├── docs/                   One review per phase + plan addendum
├── data/corpus/            The documents (not in git)
└── index/                  The built index (not in git)
```

---

## 3. Data

### 3.1 Main corpus and benchmark: Alloprof

**Alloprof** (`lyon-nlp/alloprof` on Hugging Face, Apache 2.0) is a Quebec homework-help
site. The dataset has two parts:

| Part | Content | Used for |
|---|---|---|
| Course pages | **2,350 pages** in 12 subjects (math, science, French, history, physics, chemistry, geography…) | The searchable corpus |
| Student questions | Real questions, each linked to the pages a teacher pointed to in the answer | Relevance judgments |

The questions are split into **300 dev questions** (used for tuning α, WordNet settings…)
and **2,281 test questions** (never used for tuning). Phase 5 uses a seeded random sample
of **100 test questions** (seed 42), so anyone gets the same sample.

Why Alloprof is a good benchmark for this project: the questions are long, chatty, full of
typos, and rarely use the words of the page. That is exactly the vocabulary gap the
project is about.

Downloaded with `python scripts/fetch_alloprof.py` into `data/corpus/alloprof/<subject>/`.
Titles and subjects go into a `.metadata.json` file in each folder.

### 3.2 Team corpus

`data/corpus/divers/`: **10 public documents** from the web, in all five formats (2 PDF,
3 DOCX, 2 HTML, 1 TXT, 2 CSV). It shows that the engine handles real, messy files. Its
40 queries and judgments are still to be written (`eval/queries.json`, `eval/qrels.csv`).

### 3.3 The index

| | Count |
|---|---|
| Documents | 2,360 |
| Chunks | 10,295 |
| Embedding size | 1,024 (BGE-M3) |
| Build time | ~7 min on an RTX 2060 |

---

## 4. Cleaning and preprocessing

Raw documents go through four steps before they are indexed.

### 4.1 Extraction — `search/extract.py`

Each format has its own reader:

| Format | Library | Notes |
|---|---|---|
| PDF | PyMuPDF | Page by page, so results can show the page number. Scanned PDFs (no text) are skipped: OCR is out of scope. |
| DOCX | python-docx | Paragraphs and tables |
| HTML | BeautifulSoup | Title from `<title>`, scripts and menus dropped |
| TXT | plain read | First line can be the title |
| CSV | `csv` module | One paragraph per row, as `column : value` pairs |

Bad titles (`"Microsoft Word - doc1"`, empty) are replaced by the file name
(`clean_title`). Files that can't be read are listed in `index/skipped.json` with a reason.

### 4.2 Cleaning — `search/clean.py`

Course technique: **regular expressions**.

- **HTML entities** left in text: `&amp;` → `&`, `&lt;` → `<` (only real entities, so
  `R&D` is untouched).
- **Unicode normalization**: non-breaking spaces, typographic apostrophes `’` → `'`,
  ligatures `ﬁ` → `fi`.
- **Hyphenated line ends**: `dévelop-\npement` → `développement`, but real compounds are
  kept (`aides-\nsoignants` stays `aides-soignants` if that form appears elsewhere).
- **Line unwrapping**: lines inside a paragraph are joined; paragraphs are kept.
- **Headers, footers, page numbers** (`remove_repeated_lines`): a paragraph that appears
  on at least 60% of a document's pages (digits ignored, so `Page 1 / 3` = `Page 2 / 3`)
  is removed. Bare page numbers are removed in PDFs only.

**Accents and capitals are kept** at this stage: the embedding model needs natural text.

### 4.3 Chunking — `search/chunk.py`

Course technique: **sentence segmentation**.

- A regex sentence splitter for French that knows abbreviations (`M.`, `Mme`, `etc.`,
  `p.`) and initials (`J. Dupont`).
- Sentences are packed into chunks of **at most 250 words**, with an **overlap of
  40 words** (the last sentences of a chunk start the next one), so an idea cut at a
  boundary is still found whole.
- A tiny last piece (< 50 words) is appended to the previous chunk.
- **Title prefix**: the indexed text of each chunk is `title + "\n" + text`, so a chunk
  from the middle of a page still says what the page is about. This one line is worth
  +4.2 nDCG points for the semantic branch (ablation, §10.3).

Each chunk keeps two texts: `text_raw` (as written, for the snippet) and `text_index`
(with the title, for the search).

### 4.4 Lexical form — `search/lexical.py`

For the lexical branches only (TF-IDF, BM25, word2vec), each chunk and each query is
turned into a **lexical form** with spaCy (`fr_core_news_sm`):

1. Tokenization
2. **Stopwords removed** (spaCy's French list)
3. **Lemmatization**: *conjugue → conjuguer*, *fractions → fraction*
4. Lowercase, **accents removed**: *développé → developpe*
5. Punctuation and 1-letter tokens dropped

Example:
```
"Comment calculer l'aire des triangles ?"  →  "calculer aire triangle"
```

The semantic branch never sees this form: it reads the natural text.

---

## 5. Approach: the systems compared

The project compares six systems, from the simplest to the most complete. Each one
illustrates a course concept.

| System | What it does | Course concept |
|---|---|---|
| **S1 · TF-IDF** | Cosine between sublinear TF-IDF vectors of the lexical forms | Bag of words, term–document matrix |
| **S2 · BM25 + typo** | BM25 (k1 = 1.5, b = 0.75) on lexical forms, after typo correction | Probabilistic weighting, edit distance |
| S2W · BM25 + WordNet | S2 with French WordNet synonyms added to the query | Synonymy, semantic database |
| **S3 · Semantic** | Cosine between BGE-M3 embeddings of query and chunks | Contextual dense vectors (transformers) |
| **S4 · Hybrid** | BM25 top 50 + semantic top 50, fused with weight α = 0.7 | Combining representations |
| S4 RRF | Same, but Reciprocal Rank Fusion instead of weights | Rank fusion |
| **S5 · Hybrid + reranker** | S4, then a cross-encoder reorders the top 20 documents | Cross-encoder |
| S6 · word2vec | IDF-weighted mean of skip-gram word vectors trained on the corpus | Distributional hypothesis, static vectors |

**Main system: S4 (hybrid)**, with S5 as the "best quality, slower" option. The page lets
you pick any mode, the fusion method, α, the reranker, typo correction and WordNet.

### Key choices and why

- **BGE-M3** as the embedding model: multilingual, strong in French, 1,024 dimensions.
  Benchmarked against `multilingual-e5-small` in Phase 0 (see README). It needs a GPU to
  build the index (~7 min) but only ~0.1 s on CPU to embed a query.
- **α = 0.7** (weight of the semantic branch): tuned on the 300 dev questions. The top is
  flat from 0.6 to 0.8; the plan's 0.5 was 2 points lower.
- **Weighted fusion over RRF**: 4 points better on dev (0.605 vs 0.564), 0.5 on test.
- **Typo correction only for the lexical branch**: it helps BM25 (+2 points) but not the
  transformer, which reads typos through its sub-word tokens.
- **The reranker is optional**: +1 to 2 points, but 14× slower (~0.5 s per query on GPU).

---

## 6. Architecture and pipeline

The system has two pipelines: **indexing** (offline, once) and **search** (online, per
query).

### 6.1 Indexing pipeline (offline) — `engine.build_index`

```
 data/corpus/  (PDF, DOCX, HTML, TXT, CSV)
      │
      ▼
 ┌──────────────┐  extract.extract_folder
 │ 1. Extract   │  one record per PDF page / per document
 └──────┬───────┘
        ▼
 ┌──────────────┐  clean.remove_repeated_lines + clean.clean_text
 │ 2. Clean     │  headers/footers, entities, hyphens, whitespace
 └──────┬───────┘
        ▼
 ┌──────────────┐  chunk.chunk_pages
 │ 3. Chunk     │  ≤ 250 words, 40 overlap, title prefix
 └──────┬───────┘
        │
        ├────────────────────────────┬───────────────────────────┐
        ▼                            ▼                           ▼
 ┌───────────────────┐      ┌──────────────────┐       ┌──────────────────┐
 │ 4a. Lexical form  │      │ 4b. Embeddings   │       │ 4c. Vocabulary   │
 │ lexical_prep_many │      │ BGE-M3, 1024 d   │       │ raw words+counts │
 └───┬───────┬───┬───┘      └────────┬─────────┘       └────────┬─────────┘
     ▼       ▼   ▼                   ▼                          ▼
  TF-IDF   BM25  word2vec      embeddings.npy                vocab.json
  tfidf.pkl bm25/ (S6)          (n × 1024)              (typo correction)
        │
        ▼
 index/  chunks.parquet · tfidf.pkl · bm25/ · embeddings.npy · vocab.json · meta.json
```

Run with `python scripts/build_index.py`.

### 6.2 Search pipeline (online) — `engine.search`

```
 User query: "comment calculer l'aire d'un trianlge"
      │
      ▼
 ┌─────────────────────┐  spelling.correct_query
 │ 1. Typo correction  │  trianlge → triangle  (Levenshtein vs corpus vocabulary)
 └──────┬──────────────┘
        │
        ├──────────────────────────────┐
        ▼                              ▼
 ┌──────────────────────┐     ┌───────────────────────┐
 │ 2a. Lexical branch   │     │ 2b. Semantic branch   │
 │ lexical_prep → BM25  │     │ embed_query → cosine  │
 │ (+ WordNet optional) │     │ (original query)      │
 │ top 50 chunks        │     │ top 50 chunks         │
 └──────┬───────────────┘     └──────────┬────────────┘
        └──────────────┬─────────────────┘
                       ▼
            ┌─────────────────────┐  fusion.weighted_fusion
            │ 3. Fusion           │  min-max each list, 0.7·sem + 0.3·lex
            └──────────┬──────────┘
                       ▼
            ┌─────────────────────┐  engine._group_by_document
            │ 4. Group by doc     │  doc score = best chunk (max-pooling)
            └──────────┬──────────┘
                       ▼
            ┌─────────────────────┐  rerank.rerank   (optional, S5)
            │ 5. Rerank top 20    │  cross-encoder reads (query, chunk) together
            └──────────┬──────────┘
                       ▼
            ┌─────────────────────┐  lexical.snippet
            │ 6. Snippet          │  45-word window, query terms highlighted
            └──────────┬──────────┘
                       ▼
           Top 10 documents: title, page, score, snippet,
           rank in BM25, rank in semantic, timings
```

### 6.3 Each step explained

**Step 0 — Load the index** (`engine.load_index`). Loads the chunks table, TF-IDF matrix,
BM25 index, embeddings and vocabulary once per process, and keeps them in a cache. It
reloads automatically if the index is rebuilt (it checks `meta.json`'s timestamp).

**Step 1 — Typo correction** (`spelling.correct_query`). Each word of 4+ letters that is
not in the corpus vocabulary is compared, by **Levenshtein distance**, to the corpus words
that appear at least twice. Allowed distance: 1 for words of 4–7 letters, 2 for 8+.
The closest, most frequent word wins. Also handles accents (*infirmiere → infirmière*)
and queries typed in CAPITALS (lowercased). Words with a capital letter (names) are left
alone.

**Step 2a — Lexical branch** (`lexical.lexical_prep` + `lexical.search_bm25`). The
corrected query gets the same lexical form as the chunks (lemmas, no stopwords, no
accents). BM25 scores every chunk and keeps the top 50. With WordNet on,
`wordnet_expand.expand_query` adds one synonym per word (only synonyms the index
contains) and repeats the original terms twice so they stay dominant.

**Step 2b — Semantic branch** (`semantic.embed_query` + `semantic.search_semantic`). The
**original** query (not the corrected one) is embedded by BGE-M3 into a 1,024-d vector,
L2-normalized. Since chunk vectors are normalized too, `E @ q` is the cosine similarity
with every chunk at once (one matrix product, ~10,000 rows). Top 50 kept.

**Step 3 — Fusion** (`fusion.weighted_fusion`). The two score scales are not comparable
(BM25 ≈ 0–30, cosine ≈ 0.3–0.8), so each list is **min-max normalized to [0, 1]** over its
own 50 candidates. Then `score = α · sem + (1 − α) · lex` with α = 0.7. A chunk found by
only one branch gets 0 from the other, so being found by both is rewarded.
RRF alternative: `score = Σ 1 / (60 + rank)`, ranks only, no α.

**Step 4 — Group by document** (`engine._group_by_document`). Results are shown per
document, not per chunk. A document's score is the score of its best chunk; that chunk
gives the snippet and the page number.

**Step 5 — Rerank** (`rerank.rerank`, optional). A bi-encoder (step 2b) embeds query and
chunk separately. A **cross-encoder** (`BAAI/bge-reranker-v2-m3`) reads them **together**,
so it sees which words answer which. Much more precise, much slower: it only reorders the
best chunk of the top 20 documents.

**Step 6 — Snippet** (`lexical.snippet`). Picks the 45-word window of the best chunk that
contains the most query terms, and returns the positions to highlight. `app.py` displays
it with the terms in bold.

---

## 7. Most important code

### 7.1 The main function: `search()` — `search/engine.py:226`

Everything goes through this one function. Simplified:

```python
def search(query, mode="hybrid", alpha=None, rerank=False, typo_fix=True, wordnet=False,
           top_k=10, ...):
    idx = load_index(index_dir)                                   # cached
    corrected, corrections = spelling.correct_query(query, idx["speller"])   # step 1
    query_lex = lexical.lexical_prep(corrected)                   # lemmas, no stopwords

    if mode in ("semantic", "hybrid"):                            # step 2b
        sem_query = spelling.fix_capitals(query)                  # original, not corrected
        q_vec = semantic.embed_query(model, sem_query)

    if mode == "hybrid":                                          # step 2a + 2b
        lex_hits = lexical.search_bm25(lex_query, idx["bm25"], 50, mask)
        sem_hits = semantic.search_semantic(q_vec, E, 50, mask)
        hits = fusion.weighted_fusion(lex_hits, sem_hits, alpha)  # step 3

    docs = _group_by_document(hits, chunks, n_docs)               # step 4
    if rerank:
        docs = rerank_mod.rerank(model, corrected, top 20 docs) + rest   # step 5
    # step 6: snippet + highlight for each of the top_k documents
    return {"results": [...], "corrections": ..., "timings": ...}
```

### 7.2 Fusion — `search/fusion.py:22`

```python
def minmax(scores):
    lo, hi = min(scores.values()), max(scores.values())
    if hi == lo:
        return {k: 1.0 for k in scores}          # no spread: all count as found
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}

def weighted_fusion(lex, sem, alpha):
    nl, ns = minmax(dict(lex)), minmax(dict(sem))
    fused = {row: alpha * ns.get(row, 0.0) + (1 - alpha) * nl.get(row, 0.0)
             for row in nl.keys() | ns.keys()}
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))

def rrf_fusion(lex, sem, k=60):
    fused = {}
    for hits in (lex, sem):
        for rank, (row, _) in enumerate(hits, 1):
            fused[row] = fused.get(row, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
```

### 7.3 Lexical form — `search/lexical.py:40`

```python
def _token_terms(tok, lemmatize, remove_stopwords):
    if tok.is_punct or tok.is_space or not any(c.isalnum() for c in tok.text):
        return []
    if remove_stopwords and tok.is_stop:
        return []
    word = tok.lemma_ if lemmatize and tok.lemma_.strip() else tok.text
    out = []
    for part in strip_accents(word.lower()).split():     # "à le" → two parts
        part = part.strip("'’-.")
        if remove_stopwords and part in _stopwords():
            continue
        if len(part) >= 2 or part.isdigit():
            out.append(part)
    return out
```

### 7.4 BM25 and TF-IDF — `search/lexical.py:128` and `:164`

```python
def build_tfidf(texts_lex):
    vectorizer = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, sublinear_tf=True)
    return vectorizer, vectorizer.fit_transform(texts_lex)     # rows L2-normalized

def build_bm25(texts_lex):
    index = bm25s.BM25()                                       # Lucene, k1=1.5, b=0.75
    index.index([t.split() for t in texts_lex])
    return index
```

### 7.5 Semantic search — `search/semantic.py:54` and `:61`

```python
def embed_query(model, query, name=None):
    q_pre = _prefixes(name)[0]                   # "" for BGE-M3, "query: " for e5
    return model.encode([q_pre + query], normalize_embeddings=True)[0]

def search_semantic(q_vec, E, top_k, mask=None):
    scores = E @ q_vec                           # cosine, since all vectors are normalized
    if mask is not None:
        scores = np.where(mask, scores, -np.inf) # collection / format filters
    idx = np.argpartition(-scores, k - 1)[:k]    # top k without a full sort
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx]
```

### 7.6 Typo correction — `search/spelling.py:64`

```python
def correct_word(self, word):
    plain = strip_accents(word)
    if word in self.vocab:
        return None                                  # known word: keep it
    if plain in self.by_plain:                       # only the accents differ
        return self.by_plain[plain]                  # infirmiere → infirmière
    max_d = 1 if len(plain) < 8 else 2
    matches = process.extract(plain, self.candidates, scorer=Levenshtein.distance,
                              score_cutoff=max_d, limit=20)
    if not matches:
        return None
    key, _, _ = min(matches, key=lambda m: (m[1], -self.freq[m[0]]))  # closest, then most frequent
    return self.by_plain[key]
```

### 7.7 Reranker — `search/rerank.py:27`

```python
def rerank(model, query, candidates):            # candidates: [(chunk_row, text)]
    scores = model.predict([(query, text) for _, text in candidates], batch_size=4)
    ranked = sorted(zip((row for row, _ in candidates), scores), key=lambda x: -float(x[1]))
    return [(row, float(s)) for row, s in ranked]
```

### 7.8 Metrics — `eval/metrics.py`

Written by hand so the formulas are visible:

```python
def recall_at_k(ranking, qrels, k=10):           # share of relevant docs found in top k
    relevant = {d for d, g in qrels.items() if g > 0}
    return len(relevant & set(ranking[:k])) / len(relevant)

def mrr_at_k(ranking, qrels, k=10):              # 1 / rank of the first relevant doc
    for rank, doc in enumerate(ranking[:k], start=1):
        if qrels.get(doc, 0) > 0:
            return 1.0 / rank
    return 0.0

def _dcg(grades):
    return sum((2 ** g - 1) / math.log2(rank + 1) for rank, g in enumerate(grades, start=1))

def ndcg_at_k(ranking, qrels, k=10):             # DCG / ideal DCG, graded relevance 0/1/2
    ideal = _dcg(sorted((g for g in qrels.values() if g > 0), reverse=True)[:k])
    return _dcg([qrels.get(d, 0) for d in ranking[:k]]) / ideal
```

---

## 8. Where each function is

### Engine — `search/`

| Function | Location | Role |
|---|---|---|
| `ingest` | [search/engine.py:28](search/engine.py:28) | Extract → clean → chunk a folder |
| `build_index` | [search/engine.py:67](search/engine.py:67) | Build every index file into `index/` |
| `load_index` | [search/engine.py:140](search/engine.py:140) | Load and cache the index |
| `_group_by_document` | [search/engine.py:202](search/engine.py:202) | Chunks → documents (max-pooling) |
| `search` | [search/engine.py:226](search/engine.py:226) | **The full search pipeline** |
| `extract_folder` | [search/extract.py:56](search/extract.py:56) | Read every file of a folder |
| `extract_file` | [search/extract.py:110](search/extract.py:110) | Dispatch by format (`_pdf`, `_docx`, `_html`, `_csv`, `_read_txt`) |
| `clean_title` | [search/extract.py:102](search/extract.py:102) | Replace meaningless titles by the file name |
| `clean_text` | [search/clean.py:41](search/clean.py:41) | Entities, Unicode, hyphens, whitespace |
| `remove_repeated_lines` | [search/clean.py:80](search/clean.py:80) | Headers, footers, page numbers |
| `split_sentences` | [search/chunk.py:35](search/chunk.py:35) | French regex sentence splitter |
| `chunk_document` | [search/chunk.py:75](search/chunk.py:75) | Pack sentences into overlapping chunks |
| `lexical_prep` / `lexical_prep_many` | [search/lexical.py:63](search/lexical.py:63) | Lexical form (lemmas, stopwords, accents) |
| `strip_accents` | [search/lexical.py:35](search/lexical.py:35) | *développé → developpe* |
| `snippet` | [search/lexical.py:80](search/lexical.py:80) | Best 45-word window + highlights |
| `build_tfidf` / `search_tfidf` | [search/lexical.py:128](search/lexical.py:128) | S1 |
| `build_bm25` / `search_bm25` | [search/lexical.py:164](search/lexical.py:164) | S2 |
| `load_model` | [search/semantic.py:25](search/semantic.py:25) | Load BGE-M3 (GPU fp16 if available) |
| `embed_passages` / `embed_query` | [search/semantic.py:44](search/semantic.py:44) | Text → normalized vectors |
| `search_semantic` | [search/semantic.py:61](search/semantic.py:61) | S3, cosine top-k |
| `minmax` / `weighted_fusion` | [search/fusion.py:11](search/fusion.py:11) | S4 |
| `rrf_fusion` | [search/fusion.py:35](search/fusion.py:35) | S4 RRF |
| `load_reranker` / `rerank` | [search/rerank.py:13](search/rerank.py:13) | S5 |
| `Speller.correct_word` | [search/spelling.py:64](search/spelling.py:64) | One word, Levenshtein |
| `correct_query` | [search/spelling.py:101](search/spelling.py:101) | Whole query |
| `expand_query` | [search/wordnet_expand.py:74](search/wordnet_expand.py:74) | S2W, WordNet synonyms |
| `wu_palmer_fr` | [search/wordnet_expand.py:100](search/wordnet_expand.py:100) | Wu–Palmer similarity examples |
| `train_or_load` / `doc_vector` | [search/word2vec.py:23](search/word2vec.py:23) | S6, skip-gram + IDF-weighted mean |
| all settings | [search/config.py](search/config.py) | α, top-k, chunk size, model names |

### Evaluation, scripts, page

| Function | Location | Role |
|---|---|---|
| `SYSTEMS` | [eval/run_eval.py:33](eval/run_eval.py:33) | Definition of S1–S6 as `search()` arguments |
| `run_system` | [eval/run_eval.py:74](eval/run_eval.py:74) | Score one system on every question |
| `recall_at_k`, `mrr_at_k`, `ndcg_at_k` | [eval/metrics.py:14](eval/metrics.py:14) | The metrics |
| `paired_bootstrap` | [eval/significance.py:24](eval/significance.py:24) | Significance test |
| `lexical_variant`, `semantic_variant` | [eval/ablations.py:56](eval/ablations.py:56) | Ablations |
| `main` | [scripts/build_index.py:19](scripts/build_index.py:19) | CLI to build the index |
| `main` | [scripts/fetch_alloprof.py:48](scripts/fetch_alloprof.py:48) | Download Alloprof |
| sidebar + `search(...)` call | [app.py:141](app.py:141) | Streamlit page |

---

## 9. Example: one query through the pipeline

> **Note:** this example is **illustrative**. It was written to show how each step works,
> not produced by running the system. Titles, scores and ranks are realistic but made up.

**Query typed by a student:**
```
comment calculer l'aire d'un trianlge
```

**Step 1 — Typo correction.** `trianlge` is not in the vocabulary. Length 8 → distance up
to 2 allowed. `triangle` is at distance 2 and very frequent.
```
corrected query : comment calculer l'aire d'un triangle
corrections     : [("trianlge", "triangle")]
```

**Step 2a — Lexical form and BM25.** `comment`, `l'`, `d'`, `un` are stopwords.
```
query_lex : calculer aire triangle
```
| BM25 rank | Chunk (document title) | BM25 score | min-max |
|---|---|---|---|
| 1 | A · *L'aire des triangles* | 14.2 | 1.000 |
| 2 | B · *L'aire des figures planes* | 11.0 | 0.714 |
| 3 | C · *Le triangle rectangle* | 8.1 | 0.455 |
| … | … | … | … |
| 12 | D · *Le calcul de l'aire d'un polygone* | 4.1 | 0.098 |
| 50 | (last kept) | 3.0 | 0.000 |

**Step 2b — Semantic branch.** BGE-M3 embeds the *original* query (with the typo: the
transformer reads `trianlge` through its sub-word tokens anyway).

| Sem. rank | Chunk | Cosine | min-max |
|---|---|---|---|
| 1 | A · *L'aire des triangles* | 0.71 | 1.000 |
| 2 | D · *Le calcul de l'aire d'un polygone* | 0.66 | 0.839 |
| 3 | B · *L'aire des figures planes* | 0.64 | 0.774 |
| … | C · *Le triangle rectangle* | 0.52 | 0.387 |
| 50 | (last kept) | 0.40 | 0.000 |

**Step 3 — Weighted fusion, α = 0.7.** `score = 0.7 · sem + 0.3 · lex`

| Chunk | 0.7 × sem | 0.3 × lex | Fused |
|---|---|---|---|
| A | 0.700 | 0.300 | **1.000** |
| B | 0.542 | 0.214 | **0.756** |
| D | 0.587 | 0.029 | **0.617** |
| C | 0.271 | 0.137 | **0.408** |

Note D: BM25 ranked it only 12th, but the semantic branch saw that "calcul de l'aire d'un
polygone" answers the question, so fusion lifts it to 3rd. C is the opposite: it contains
the word *triangle* but is about a different topic, so it drops.

**Step 4 — Group by document.** If several chunks of *L'aire des triangles* are in the
list, only the best one is kept (score 1.000).

**Step 5 — Rerank (if enabled).** The cross-encoder reads each (question, chunk) pair and
confirms A first; it could swap B and D if D's text answers more directly.

**Step 6 — Result shown on the page:**
```
1. L'aire des triangles                      math · page 1 · score 1.000
   … Pour **calculer** l'**aire** d'un **triangle**, on multiplie la base par la
   hauteur et on divise par 2 : A = (b × h) / 2 …
   BM25 rank 1 · semantic rank 1

2. L'aire des figures planes                 math · page 1 · score 0.756
3. Le calcul de l'aire d'un polygone         math · page 1 · score 0.617
…
Correction applied: trianlge → triangle
```

**What a pure keyword search would do with the student's other wording**
(*"comment on trouve la surface d'un triangle"*): `surface` ≠ `aire`, so BM25 relies on
`triangle` alone and ranks C (*Le triangle rectangle*) high. The semantic branch knows
*surface* ≈ *aire* and still finds A. This is the vocabulary gap the project solves.

---

## 10. Evaluation and results

### 10.1 Metrics

- **Recall@10**: share of the relevant documents found in the top 10.
- **MRR@10**: 1 / rank of the first relevant document (1.0 if it's first, 0.5 if second…).
- **nDCG@10**: rewards relevant documents near the top, with graded relevance (0/1/2). The
  main metric.

Run with `python -m eval.run_eval --sample 100`.

### 10.2 Results on 100 Alloprof test questions

| System | Recall@10 | MRR@10 | nDCG@10 | ms / query |
|---|---|---|---|---|
| S1 · TF-IDF | 0.614 | 0.405 | 0.442 | 11 |
| S2 · BM25 + typo | 0.591 | 0.385 | 0.427 | 8 |
| S2W · BM25 + WordNet | 0.561 | 0.390 | 0.424 | 15 |
| S6 · word2vec | 0.456 | 0.296 | 0.330 | 15 |
| S3 · Semantic (BGE-M3) | 0.715 | 0.519 | 0.561 | 42 |
| S4 · Hybrid RRF | 0.739 | 0.533 | 0.571 | 33 |
| **S4 · Hybrid weighted α = 0.7** | 0.715 | **0.544** | 0.576 | 33 |
| **S5 · Hybrid + reranker** | **0.775** | 0.539 | **0.587** | 506 |

(Median time without snippets, RTX 2060.)

**The ranking is the one the course predicts:**
word2vec < lexical (TF-IDF, BM25) < contextual (BGE-M3) ≤ hybrid ≤ hybrid + reranker.

### 10.3 What we learned

- **Semantic search is the big step**: +13.4 nDCG points over BM25, statistically
  significant (p < 0.001, paired bootstrap and Wilcoxon).
- **Hybrid and reranker add 1–2 points each**, on dev and test, but on 100 questions this
  is within noise (not significant).
- **TF-IDF is slightly ahead of BM25** on these long, chatty questions (not significant).
- **WordNet is neutral** (polysemy, and the semantic branch already covers synonyms).
  **word2vec is significantly worse than BM25** (−9.7 points): averaged static vectors
  capture relatedness (*fraction → dénominateur*), not the meaning of a question.
- **Ablations** (each preprocessing choice removed one at a time):

  | Removed | BM25 Δ nDCG | Semantic Δ nDCG |
  |---|---|---|
  | Stopword removal | −8.3 | — |
  | Lemmatization | −1.4 | — |
  | Title prefix | −1.5 | −4.2 |

  Every choice helps; the title prefix is the cheapest gain (one line of code).

- **Error analysis** (20 of 100 questions with no relevant page in the top 10): mostly
  not ranking bugs. Incomplete judgments (a correct page that the teacher didn't link),
  questions that are an exercise statement and not a topic, image-only questions, and the
  reranker sometimes misled by a long word problem. Details in `docs/phase5_review.md` §5.

---

## 11. Limitations and next steps

**Limitations**
- Only 100 test questions: small effects (1–2 points) can't be shown significant. The full
  2,281 run (~25 min) would settle them.
- Alloprof judgments are incomplete, so the scores are a lower bound.
- Alloprof pages are flat text with LaTeX: LaTeX commands become search terms.
- Typos 3+ edits away aren't corrected (the semantic branch covers them).
- Building the index and running the reranker need a GPU to be practical.
- α is tuned on Alloprof; the team corpus may prefer another value.

**Next steps**
- Grow the team corpus to 50–100 documents, write ~40 queries, judge them, evaluate
  (`python -m eval.run_eval --dataset team`).
- Optional full 2,281-question test run.

---

## How to run

```powershell
.\.venv\Scripts\python.exe scripts\build_index.py                 # build the index
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8510   # the search page
.\.venv\Scripts\python.exe -m eval.run_eval --sample 100          # the evaluation
.\.venv\Scripts\python.exe -m pytest                              # 111 tests
```
