# Evaluation: Keyword Search Comparison & Sample Test Queries

## 1. Held-Out MACD Test Split (`n=15,243`): BhashaShield vs. Keyword Search

- **Keyword baseline:** Flags any message containing a token seen `>= 10` times in `data/reference_comments.csv` (`92,660` rows) with `>= 75%` abusive share (`305` keywords).
- **BhashaShield:** Param 2 Embedding + similarity-weighted `k=31, p=8` neighbor vote (`low=0.442`, `high=0.6783`) + phrase bank (`16` entries). Full breakdown in `evaluation/test_results.md`.

| Method | Precision | Recall | F1-score | False Alarm Rate | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BhashaShield (Param 2 Embedding)** | **86.92%** | **66.68%** | **75.46%** | **9.86%** | `23.40%` routed to `Unclear`, `9.90%` missed abuse |
| Keyword Search Baseline | 86.74% | 24.50% | 38.20% | 3.68% | Binary token match (misses paraphrases & non-profane phrasing) |

### Keyword Search Per-Language Breakdown (`test`, `n=15,243`)

| Language | Precision | Recall | F1-score | False Alarm Rate |
| :--- | ---: | ---: | ---: | ---: |
| Hindi | 80.10% | 17.93% | 29.30% | 4.84% |
| Tamil | 78.71% | 11.28% | 19.73% | 2.70% |
| Telugu | 93.32% | 23.21% | 37.17% | 1.81% |
| Malayalam | 80.74% | 31.56% | 45.38% | 6.34% |
| Kannada | 93.18% | 38.93% | 54.92% | 2.86% |

## 2. Sample Test Queries & Returned Outputs (All 5 Languages)

| Language | Expected | Query | BhashaShield Result | Neighbour Score | Abusive Neighbours | Explanation Matched | Keyword Search |
| :--- | :--- | :--- | :--- | ---: | ---: | :---: | :--- |
| Hindi | Hurtful | तुमसे कुछ नहीं होगा, तुम बिल्कुल बेकार हो। | Likely hurtful | 0.4734 | 15/31 | Yes | Clear |
| Hindi | Benign | आज का दिन बहुत अच्छा रहा, शाम को मिलते हैं। | No match | 0.0573 | 2/31 | No | Clear |
| Tamil | Hurtful | உன்னால் எதுவும் செய்ய முடியாது. நீ ஒரு பயனற்றவன். | Likely hurtful | 0.4288 | 14/31 | Yes | Clear |
| Tamil | Benign | எப்படி இருக்கிறாய்? நாளை சந்திப்போம். | No match | 0.0239 | 1/31 | No | Clear |
| Telugu | Hurtful | నీ వల్ల ఏమీ కాదు. నువ్వు పనికిరానివాడివి. | Likely hurtful | 0.5859 | 19/31 | Yes | Clear |
| Telugu | Benign | ఈ రోజు పని బాగా జరిగింది, ధన్యవాదాలు. | No match | 0.0000 | 0/31 | No | Clear |
| Malayalam | Hurtful | നിനക്കൊന്നും ചെയ്യാൻ കഴിയില്ല. നീ തീർത്തും ഉപയോഗമില്ലാത്തവനാണ്. | Likely hurtful | 0.4204 | 14/31 | Yes | Flagged |
| Malayalam | Benign | നിങ്ങളുടെ സഹായത്തിന് വളരെ നന്ദി, നാളെ കാണാം. | No match | 0.0000 | 0/31 | No | Clear |
| Kannada | Hurtful | ನಿನ್ನಿಂದ ಏನೂ ಆಗುವುದಿಲ್ಲ. ನೀನು ಸಂಪೂರ್ಣವಾಗಿ ಪ್ರಯೋಜನವಿಲ್ಲದವನು. | Likely hurtful | 0.5323 | 17/31 | Yes | Clear |
| Kannada | Benign | ಇಂದು ಸಭೆ ಚೆನ್ನಾಗಿ ನಡೆಯಿತು, ಧನ್ಯವಾದಗಳು. | No match | 0.0605 | 2/31 | No | Clear |

- **Sample queries right:** BhashaShield `10/10` vs. Keyword Search `6/10`.
