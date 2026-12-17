# BhashaShield

BhashaShield is a mobile-friendly web app that checks whether a message resembles known abusive comments across Hindi, Tamil, Telugu, Malayalam, and Kannada using **Param 2 Embedding** and cosine similarity against a balanced MACD reference corpus.

## Project Structure

- `app/embed.py`: `embed(list_of_texts)` returning L2-normalized vectors (`EMBED_MODE=mock|api`).
- `app/search.py`: `SearchIndex` scoring against the 15 nearest reference comments and optional phrase-bank matching.
- `app/main.py`: Stateless FastAPI backend (`/api/health`, `/api/config`, `/api/analyze`, `/` static UI). Never saves or logs messages.
- `scripts/prepare_data.py`: Samples 2,000 rows per label (`0` = abusive, `1` = non-abusive) per language from `dataset_80_10_10/` into `data/reference_comments.csv`.
- `scripts/build_index.py`: Builds `data/vectors_mock.npy` or `data/vectors_api.npy` depending on `EMBED_MODE`.
- `scripts/evaluate.py`: Evaluates accuracy, precision, recall, and F1 on MACD `val` or `test` splits.
- `web/index.html`, `web/style.css`, `web/app.js`: Mobile-first UI with `localStorage` timeline, 3-of-10 sender alerts, JSON export, and `textContent`-only DOM rendering.
- `config.json`: Single config file for scoring, phrase-bank, and sender-alert thresholds.
- `data/phrase_bank.json`: Schema and empty placeholder structure for reviewed phrase-bank explanations and replies.

## Setup & Usage

1. Activate the virtual environment and install dependencies:
   ```powershell
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Configure environment variables by copying `.env.example` to `.env`:
   - `EMBED_MODE=mock` uses deterministic hashed character n-grams for offline pipeline testing.
   - `EMBED_MODE=api` uses `PARAM2_EMBED_URL` and `PARAM2_API_KEY`.

3. Prepare the balanced reference dataset (`20,000` comments):
   ```powershell
   .\venv\Scripts\python.exe scripts/prepare_data.py
   ```

4. Build the reference vector index for the active `EMBED_MODE`:
   ```powershell
   .\venv\Scripts\python.exe scripts/build_index.py
   ```

5. Evaluate on MACD validation or test splits:
   ```powershell
   .\venv\Scripts\python.exe scripts/evaluate.py --split val --max-per-language 300
   ```

6. Start the web app:
   ```powershell
   .\venv\Scripts\uvicorn.exe app.main:app --reload
   ```
   Open `http://127.0.0.1:8000/` in a browser.
