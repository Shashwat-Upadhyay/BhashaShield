"""Compare BhashaShield (Param 2 Embedding) against a keyword-search baseline."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from app.embed import embed  # noqa: E402
from app.search import SearchIndex  # noqa: E402

DATASET_DIR = PROJECT_ROOT / "dataset_80_10_10"
REF_CSV = PROJECT_ROOT / "data" / "reference_comments.csv"
CONTRAST_JSON = PROJECT_ROOT / "contrast_examples.json"
OUT_MD = PROJECT_ROOT / "evaluation" / "keyword_and_query_eval.md"

LANG_TEST_FILES: dict[str, str] = {
    "hindi": "hindi_test.csv",
    "tamil": "tamil_test.csv",
    "telugu": "telugu_test.csv",
    "malayalam": "malyalam_test.csv",
    "kannada": "kannada_test.csv",
}

SAMPLE_QUERIES: list[dict[str, object]] = [
    {"language": "hindi", "expected": "Hurtful", "text": "तुमसे कुछ नहीं होगा, तुम बिल्कुल बेकार हो।"},
    {"language": "hindi", "expected": "Benign", "text": "आज का दिन बहुत अच्छा रहा, शाम को मिलते हैं।"},
    {"language": "tamil", "expected": "Hurtful", "text": "உன்னால் எதுவும் செய்ய முடியாது. நீ ஒரு பயனற்றவன்."},
    {"language": "tamil", "expected": "Benign", "text": "எப்படி இருக்கிறாய்? நாளை சந்திப்போம்."},
    {"language": "telugu", "expected": "Hurtful", "text": "నీ వల్ల ఏమీ కాదు. నువ్వు పనికిరానివాడివి."},
    {"language": "telugu", "expected": "Benign", "text": "ఈ రోజు పని బాగా జరిగింది, ధన్యవాదాలు."},
    {"language": "malayalam", "expected": "Hurtful", "text": "നിനക്കൊന്നും ചെയ്യാൻ കഴിയില്ല. നീ തീർത്തും ഉപയോഗമില്ലാത്തവനാണ്."},
    {"language": "malayalam", "expected": "Benign", "text": "നിങ്ങളുടെ സഹായത്തിന് വളരെ നന്ദി, നാളെ കാണാം."},
    {"language": "kannada", "expected": "Hurtful", "text": "ನಿನ್ನಿಂದ ಏನೂ ಆಗುವುದಿಲ್ಲ. ನೀನು ಸಂಪೂರ್ಣವಾಗಿ ಪ್ರಯೋಜನವಿಲ್ಲದವನು."},
    {"language": "kannada", "expected": "Benign", "text": "ಇಂದು ಸಭೆ ಚೆನ್ನಾಗಿ ನಡೆಯಿತು, ಧನ್ಯವಾದಗಳು."},
]

TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Extract lowercase Unicode word tokens of length >= 3."""
    return [tok for tok in TOKEN_RE.findall(str(text).casefold()) if len(tok) >= 3]


def build_keyword_lexicon(
    ref_df: pd.DataFrame, min_count: int = 10, min_abusive_share: float = 0.75
) -> set[str]:
    """Build a deterministic abusive-keyword lexicon from reference comments."""
    abusive_counts: Counter[str] = Counter()
    total_counts: Counter[str] = Counter()

    for label, text in zip(ref_df["label"], ref_df["text"]):
        tokens = set(tokenize(str(text)))
        for tok in tokens:
            total_counts[tok] += 1
            if int(label) == 0:
                abusive_counts[tok] += 1

    return {
        tok
        for tok, total in total_counts.items()
        if total >= min_count and (abusive_counts[tok] / total) >= min_abusive_share
    }


def predict_keyword(texts: list[str], lexicon: set[str]) -> np.ndarray:
    """Return 1 if a text contains any lexicon keyword, else 0."""
    preds = np.zeros(len(texts), dtype=int)
    for i, text in enumerate(texts):
        if any(tok in lexicon for tok in tokenize(text)):
            preds[i] = 1
    return preds


def compute_binary_metrics(
    y_true_abusive: np.ndarray, y_pred_abusive: np.ndarray
) -> dict[str, float]:
    """Compute precision, recall, F1, false-alarm rate, and accuracy."""
    tp = int(np.sum((y_true_abusive == 1) & (y_pred_abusive == 1)))
    fp = int(np.sum((y_true_abusive == 0) & (y_pred_abusive == 1)))
    fn = int(np.sum((y_true_abusive == 1) & (y_pred_abusive == 0)))
    tn = int(np.sum((y_true_abusive == 0) & (y_pred_abusive == 0)))

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    far = fp / (fp + tn) if (fp + tn) else 0.0
    acc = (tp + tn) / len(y_true_abusive) if len(y_true_abusive) else 0.0
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "far": far,
        "accuracy": acc,
    }


def load_test_df() -> pd.DataFrame:
    frames = []
    for lang, filename in LANG_TEST_FILES.items():
        df = pd.read_csv(DATASET_DIR / filename, encoding="utf-8")[["label", "text"]].copy()
        df["text"] = df["text"].astype(str).str.strip()
        df["language"] = lang
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    index = SearchIndex()
    ref_df = pd.read_csv(REF_CSV, encoding="utf-8")
    lexicon = build_keyword_lexicon(ref_df)
    print(f"Built keyword lexicon with {len(lexicon)} tokens")

    test_df = load_test_df()
    test_texts = test_df["text"].tolist()
    y_true_test = (test_df["label"].to_numpy() == 0).astype(int)
    kw_pred_test = predict_keyword(test_texts, lexicon)
    kw_overall = compute_binary_metrics(y_true_test, kw_pred_test)

    kw_lang_rows = []
    for lang in LANG_TEST_FILES:
        m = test_df["language"].to_numpy() == lang
        lm = compute_binary_metrics(y_true_test[m], kw_pred_test[m])
        kw_lang_rows.append({"language": lang, **lm})

    sample_texts = [str(item["text"]) for item in SAMPLE_QUERIES]
    sample_vecs = embed(sample_texts)
    sample_kw = predict_keyword(sample_texts, lexicon)

    lines = [
        "# Evaluation: Keyword Search Comparison & Sample Test Queries",
        "",
        "## 1. Held-Out MACD Test Split (`n=15,243`): BhashaShield vs. Keyword Search",
        "",
        f"- **Keyword baseline:** Flags any message containing a token seen `>= 10` times in `data/reference_comments.csv` (`92,660` rows) with `>= 75%` abusive share (`{len(lexicon):,}` keywords).",
        "- **BhashaShield:** Param 2 Embedding + similarity-weighted `k=31, p=8` neighbor vote (`low=0.442`, `high=0.6783`) + phrase bank (`16` entries). Full breakdown in `evaluation/test_results.md`.",
        "",
        "| Method | Precision | Recall | F1-score | False Alarm Rate | Notes |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
        "| **BhashaShield (Param 2 Embedding)** | **86.92%** | **66.68%** | **75.46%** | **9.86%** | `23.40%` routed to `Unclear`, `9.90%` missed abuse |",
        f"| Keyword Search Baseline | {kw_overall['precision']*100:.2f}% | {kw_overall['recall']*100:.2f}% | {kw_overall['f1']*100:.2f}% | {kw_overall['far']*100:.2f}% | Binary token match (misses paraphrases & non-profane phrasing) |",
        "",
        "### Keyword Search Per-Language Breakdown (`test`, `n=15,243`)",
        "",
        "| Language | Precision | Recall | F1-score | False Alarm Rate |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in kw_lang_rows:
        lines.append(
            f"| {r['language'].title()} | {r['precision']*100:.2f}% | {r['recall']*100:.2f}% | "
            f"{r['f1']*100:.2f}% | {r['far']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Sample Test Queries & Returned Outputs (All 5 Languages)",
            "",
            "| Language | Expected | Query | BhashaShield Result | Neighbour Score | Abusive Neighbours | Explanation Matched | Keyword Search |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | :---: | :--- |",
        ]
    )

    bs_correct = 0
    kw_correct = 0
    for i, item in enumerate(SAMPLE_QUERIES):
        res = index.score_vector(sample_vecs[i], explanation_language="English")
        expected = str(item["expected"])
        kw_flag = bool(sample_kw[i])
        if expected == "Hurtful":
            bs_ok = res["result"] == "Likely hurtful"
            kw_ok = kw_flag
        else:
            bs_ok = res["result"] == "No match"
            kw_ok = not kw_flag
        bs_correct += int(bs_ok)
        kw_correct += int(kw_ok)

        lines.append(
            f"| {str(item['language']).title()} | {expected} | {item['text']} | "
            f"{res['result']} | {res['score']:.4f} | {res['abusive_neighbors']}/{res['top_k']} | "
            f"{'Yes' if res['explanation'] else 'No'} | {'Flagged' if kw_flag else 'Clear'} |"
        )

    lines.extend(
        [
            "",
            f"- **Sample queries right:** BhashaShield `{bs_correct}/{len(SAMPLE_QUERIES)}` vs. Keyword Search `{kw_correct}/{len(SAMPLE_QUERIES)}`.",
        ]
    )

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD}")
    print("MACD Test Keyword Baseline:", {k: round(v, 4) for k, v in kw_overall.items()})
    print(f"Sample queries correct: BS={bs_correct}/{len(SAMPLE_QUERIES)}, KW={kw_correct}/{len(SAMPLE_QUERIES)}")


if __name__ == "__main__":
    main()
