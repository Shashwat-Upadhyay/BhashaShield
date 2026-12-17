# BhashaShield

BhashaShield is a mobile-friendly web app that checks whether an incoming message resembles known abusive comments across **Hindi, Tamil, Telugu, Malayalam, and Kannada** using **Param 2 Embedding** and cosine similarity—without saving or logging user messages on the server.

---

## What It Does & Who It's For

### What It Does
1. Embeds an incoming message with **Param 2 Embedding** and compares it against a balanced `92,660`-comment reference corpus (`9,266` abusive and `9,266` non-abusive comments per language from MACD).
2. Computes a similarity-weighted abusive share over the **31 nearest neighbours** (`clip(similarity, 0) ** 8`) and classifies the message as **Likely hurtful** (`>= 0.6783`), **Unclear** (`0.442–0.6783`), or **No match** (`< 0.442`).
3. Checks a curated bilingual **phrase bank** (`data/phrase_bank.json`) for close matches (`>= 0.80` for Hindi/English explanations and calm reply suggestions; `>= 0.85` to flag known non-profane putdowns or sarcasm).
4. Tracks the user's history strictly in browser `localStorage` (`bhashashield_timeline_v1`) with JSON export and raises an alert when **3 of a sender's last 10 messages** are flagged.

### Who It's For
- Everyday social media and messaging users across India (especially women, students, creators, and regional-language users) who receive hurtful DMs or comments in Indian scripts and want a private second opinion plus calm reply options.
- Community moderators, educators, and helpline/support teams tracking repeat harassment from the same sender over time without uploading private logs to a server database.

---

## Languages Tested

- **Abusive-comment reference & evaluation (5 Indian languages):** Hindi, Tamil, Telugu, Malayalam, and Kannada.
- **Explanation & suggested-reply output languages:** English and Hindi.

---

## Every Model Call

**Param 2 Embedding** is the **only** AI model used anywhere in BhashaShield. No LLM, re-ranker, translation model, OCR engine, or server-side speech library is used. All model calls go through the single function `embed(list_of_texts)` in `app/embed.py` (`EMBED_MODE=api` for Param 2 Embedding, or `EMBED_MODE=mock` deterministic hashed character n-grams for offline pipeline tests):

| File | Function / Call Site | When It Runs | What It Embeds |
| :--- | :--- | :--- | :--- |
| `app/embed.py` | `embed()` -> `_embed_api()` | Central model wrapper | Sends batches (`<= 128`) to `PARAM2_EMBED_URL` (`PARAM2_MODEL`, default `param2-embedding`) and L2-normalizes vectors (`2048`-d `float32`). |
| `app/search.py` | `SearchIndex.__init__()` | Once on server/index startup | Embeds the `16` curated phrases in `data/phrase_bank.json`. |
| `app/search.py` | `SearchIndex.analyze()` (via `POST /api/analyze`) | Once per user message check | Embeds the `1` submitted message (`message` is never saved or logged). |
| `scripts/build_index.py` | `build_vectors()` | Offline index build | Embeds `data/reference_comments.csv` (`92,660` rows) into `data/vectors_api.npy` (or `vectors_mock.npy`). |
| `scripts/tune_knn.py` | `load_or_embed_validation()` | Offline tuning (cached) | Embeds `10,000` balanced MACD validation rows once and caches to `data/val_tune_vectors_api_1000_s42.npy`. |
| `scripts/evaluate.py` | `evaluate_split()` | Offline evaluation | Embeds validation or test split comments. |
| `scripts/compare_keyword.py` | `main()` | Offline benchmark | Embeds `10` sample multilingual queries for comparison against keyword search. |

*(The optional microphone button in `web/app.js` uses only the browser's native `SpeechRecognition` / `webkitSpeechRecognition` accessibility API—no external speech library.)*

---

## Results & Evaluation

Full reports are stored in [`evaluation/`](evaluation/):
- [`evaluation/knn_tuning.md`](evaluation/knn_tuning.md): `16`-configuration grid search (`k ∈ {5, 15, 31, 51}`, `p ∈ {1, 2, 4, 8}`) on `10,000` balanced MACD validation rows.
- [`evaluation/test_results.md`](evaluation/test_results.md): Held-out MACD test split (`n=15,243`) evaluation using the chosen `#1` configuration (`k=31, p=8, low=0.442, high=0.6783`).
- [`evaluation/keyword_and_query_eval.md`](evaluation/keyword_and_query_eval.md): Comparison against a `305`-token keyword baseline and `10` concrete multilingual test queries.

### Held-Out Test Split (`n=15,243`, Param 2 Embedding)

| Scope | n_test | Precision | Recall | F1-score | False Alarm Rate | Missed Abuse Rate | Unclear Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (BhashaShield)** | 15,243 | **86.92%** | **66.68%** | **75.46%** | **9.86%** | **9.90%** | **23.40%** |
| Hindi | 3,364 | 88.96% | 59.85% | 71.56% | 8.06% | 12.79% | 23.60% |
| Tamil | 3,000 | 83.80% | 69.72% | 76.11% | 11.95% | 9.36% | 20.90% |
| Telugu | 3,000 | 91.33% | 72.70% | 80.95% | 7.52% | 8.63% | 20.03% |
| Malayalam | 2,585 | 85.84% | 56.43% | 68.10% | 7.84% | 9.98% | 28.67% |
| Kannada | 3,294 | 84.54% | 72.95% | 78.32% | 13.37% | 8.43% | 24.41% |

### BhashaShield vs. Keyword Search Baseline (`test`, `n=15,243`)

| Method | Precision | Recall | F1-score | False Alarm Rate |
| :--- | ---: | ---: | ---: | ---: |
| **BhashaShield (Param 2 Embedding)** | **86.92%** | **66.68%** | **75.46%** | 9.86% |
| Keyword Search Baseline (`305` tokens) | 86.74% | 24.50% | 38.20% | 3.68% |

On `10` representative hurtful and benign queries across all 5 languages (`evaluation/keyword_and_query_eval.md`), BhashaShield answered **10/10** correctly (`Likely hurtful` with explanations on hurtful queries; `No match` on benign queries), compared to **6/10** for keyword search.

---

## Project Structure

- `app/embed.py`: `embed(list_of_texts)` returning L2-normalized vectors (`EMBED_MODE=mock|api`).
- `app/search.py`: `SearchIndex` scoring (`top_k=31`, `similarity_power=8` in `config.json`) and phrase-bank lookup/escalation.
- `app/main.py`: Stateless FastAPI backend (`/api/health`, `/api/config`, `/api/analyze`, static UI). Never saves or logs messages.
- `scripts/prepare_data.py`: Samples `9,266` rows per label (`0` = abusive, `1` = non-abusive) per language from `dataset_80_10_10/` into `data/reference_comments.csv` (`92,660` total).
- `scripts/build_index.py`: Builds `data/vectors_mock.npy` or `data/vectors_api.npy` depending on `EMBED_MODE`.
- `scripts/tune_knn.py`: Tunes `(k, p, low, high)` on balanced MACD validation data and writes `evaluation/knn_tuning.md`.
- `scripts/evaluate.py`: Evaluates accuracy, precision, recall, and F1 on MACD `val` or `test` splits.
- `scripts/compare_keyword.py`: Compares BhashaShield against a keyword lexicon baseline and logs sample queries to `evaluation/keyword_and_query_eval.md`.
- `web/index.html`, `web/style.css`, `web/app.js`: Mobile-first UI with `localStorage` timeline, `3-of-10` sender alerts, JSON export, `textContent`-only DOM rendering, and optional browser voice input.
- `config.json`: Single config file for scoring, phrase-bank, and sender-alert thresholds.
- `data/phrase_bank.json`: Curated bilingual explanations and suggested replies (`16` entries across 5 languages).

---

## How to Run

1. Create/activate a virtual environment and install dependencies:
   ```powershell
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Configure environment variables by copying `.env.example` to `.env`:
   - `EMBED_MODE=mock` uses deterministic hashed character n-grams for offline pipeline testing.
   - `EMBED_MODE=api` uses `PARAM2_EMBED_URL` and `PARAM2_API_KEY` (plus optional `PARAM2_MODEL`, `PARAM2_BATCH_SIZE`).

3. Prepare the balanced reference dataset (`92,660` comments from `dataset_80_10_10/`):
   ```powershell
   .\venv\Scripts\python.exe scripts/prepare_data.py
   ```

4. Build the reference vector index for the active `EMBED_MODE`:
   ```powershell
   .\venv\Scripts\python.exe scripts/build_index.py
   ```

5. *(Optional)* Run tuning, split evaluation, or keyword comparison:
   ```powershell
   .\venv\Scripts\python.exe scripts/tune_knn.py
   .\venv\Scripts\python.exe scripts/evaluate.py --split val --max-per-language 300
   .\venv\Scripts\python.exe scripts/compare_keyword.py
   ```

6. Start the web app:
   ```powershell
   .\venv\Scripts\uvicorn.exe app.main:app --reload
   ```
   Open `http://127.0.0.1:8000/` in a browser.

---

## Credits

- **Dataset:** Multilingual Abusive Comment Detection at Scale (**MACD**, `dataset_80_10_10`) by ShareChat AI (Hindi, Tamil, Telugu, Malayalam, Kannada).
- **Embedding Model:** **Param 2 Embedding** (the sole AI model used in BhashaShield).
- **Libraries:** FastAPI, Uvicorn, HTTPX, NumPy, pandas, and python-dotenv; Web Speech API (`SpeechRecognition`) for optional browser accessibility input.
