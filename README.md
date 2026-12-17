<div align="center">

<img src="assets/brandpulse_logo.png" alt="BrandPulse AI Logo" width="520" />

# BrandPulse AI – Sentiment Analysis on Twitter Data (NLP)

**Analyze. Understand. Act.**

An end-to-end Natural Language Processing classification and interactive analytics platform that classifies social-media-style text into **Positive**, **Neutral**, and **Negative** sentiment using both Classical Machine Learning (**TF-IDF + Logistic Regression**) and Deep Learning (**TensorFlow/Keras LSTM**), backed by a dark-navy **Streamlit** Analytics Console.

[![Python](https://img.shields.io/badge/Python-3.13.5-2589FF?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.10.0-0EA5E9?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.0-14B8A6?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-2589FF?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-7.2.0-38BDF8?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![NLTK](https://img.shields.io/badge/NLTK-3.10.4-0891B2?style=for-the-badge)](https://www.nltk.org/)

**Repository:** [https://github.com/misbba/BrandPulse-AI](https://github.com/misbba/BrandPulse-AI) · **Category:** Natural Language Processing (Persevex AI Internship Project)

</div>

---

## Live Demo

The **BrandPulse AI – Analytics Console** is deployed on **Streamlit Community Cloud**.

- **Live Application:** [Launch BrandPulse AI](https://brandpulse-ai-b7dapsdbdwxbcchjujvrhi.streamlit.app/)
- **Deployment Platform:** Streamlit Community Cloud
- **GitHub Repository:** [BrandPulse AI](https://github.com/misbba/BrandPulse-AI)
- **Data Disclosure:** Uses the provided **120-record synthetic sample dataset** (`data/texts.csv`). BrandPulse AI does **not** connect to a live Twitter/X API or stream real social-media posts.

---

## 1. Project Overview & Problem Statement

Sentiment analysis is the NLP task of determining the emotional polarity or subjective tone expressed in written text (**Positive**, **Neutral**, or **Negative**). For organizations monitoring product launches, customer support feedback, or brand mentions on social-media channels, automated text classification makes it possible to separate actionable complaints from praise and factual updates without manual triage.

**Problem Explored:** Short social-media-style messages present classic NLP challenges: noisy formatting (URLs, `@mentions`, hashtags, punctuation), inflection variants (`solved`/`solve`, `broken`/`break`), negation cues (`not useful`, `didn't solve`) whose removal can invert sentiment, and unseen terminology when evaluating on held-out templates.

**Objective of BrandPulse AI:**
- Build a transparent, reproducible, leakage-free NLP pipeline comparing a classical linear approach (**TF-IDF + Logistic Regression**) against a recurrent neural network (**TensorFlow/Keras LSTM**).
- Enforce strict negation preservation and template-group isolation across predefined splits (`train` / `validation` / `test`).
- Operationalize saved models and evaluation artifacts inside an interactive **Streamlit** Analytics Console for simulated stream monitoring, single-text inference, CSV batch scoring, and quantitative model comparison.

> **Scope & Synthetic Dataset Notice:** Every model, metric, and simulated replay feed in this repository is built on the starter **120-record synthetic corpus** ([`data/texts.csv`](data/texts.csv)). Small templated data is suited for demonstrating NLP mechanics and leakage controls rather than production generalization.

---

## 2. Key Features

- **Audited, Negation-Preserving Text Cleaning (`src/preprocessing.py`):** Applies lowercasing, URL/mention removal, `#` marker removal (preserving hashtag words), contraction expansion (`can't`, `won't`, `didn't`), Penn Treebank POS-tagged WordNet lemmatization, and stop-word filtering that retains 12 negation cues (`not`, `no`, `never`, etc.).
- **Three-Class Sentiment Classification:** Predicts `negative`, `neutral`, and `positive` labels alongside per-class probability scores and confidence values.
- **Leakage-Free Classical NLP (`src/classical_model.py`):** Fits TF-IDF vectorization and Logistic Regression strictly on training text (`n = 72`), tunes candidates on validation (`n = 24`), and evaluates once on test (`n = 24`).
- **Leakage-Free Deep Learning (`src/lstm_model.py`):** Fits Keras `Tokenizer` with `<UNK>` (`index = 1`) on training text only, post-pads sequences to length `12`, trains an `Embedding -> LSTM -> Softmax` network with validation `EarlyStopping`, and exports training curves.
- **Head-to-Head Model Evaluation & Artifacts (`results/`):** Computes Accuracy, Macro Precision, Macro Recall, Macro F1, per-class classification reports, and dark-navy/cyan confusion matrix plots for validation and test splits.
- **Three-Page Interactive Streamlit Console (`app.py`, `src/dashboard_service.py`):**
  - **Overview:** Simulated 24-hour synthetic tweet replay, KPI summary cards, sentiment bar/donut charts, hourly trend spline, feed table, and quick text preview.
  - **Analyze Text & CSV:** Side-by-side single-text inference from both saved models with probability bar charts, padded token IDs, batch CSV scoring, and prediction CSV download.
  - **Model Comparison:** Synthetic corpus summary cards, comparison metrics table, grouped test bar chart, interactive test/validation confusion matrices, and LSTM loss/accuracy learning curves.

---

## 3. Technology Stack

| Category | Technologies & Verified Versions | Role in BrandPulse AI |
| :--- | :--- | :--- |
| **Programming Language** | `Python 3.13.5` | Core runtime for preprocessing, training, testing, and dashboard execution |
| **Data Processing** | `pandas 3.1.2`, `numpy 2.5.5` | Dataset auditing, split validation, numeric arrays, and CSV batch exports |
| **Natural Language Processing** | `nltk 3.10.4` (`stopwords`, `wordnet`, `omw-1.4`, `averaged_perceptron_tagger_eng`), TF-IDF | Stop-word curation, POS-aware lemmatization, and n-gram weighting |
| **Classical Machine Learning** | `scikit-learn 1.10.0`, `joblib 1.6.0` | `TfidfVectorizer`, `LogisticRegression`, multiclass metrics, and serialization |
| **Deep Learning** | `tensorflow 2.22.0`, `keras 3.16.0` | `Tokenizer`, `pad_sequences`, `Embedding`, `LSTM`, `EarlyStopping`, `.keras` persistence |
| **Visualization** | `plotly 7.2.0`, `matplotlib 3.11.2`, `wordcloud 1.9.6` | Interactive dark-navy dashboard charts, static confusion matrices/curves, notebook EDA |
| **Web Application** | `streamlit 1.68.0` | Three-page Analytics Console (`app.py`) with custom dark theme (`.streamlit/config.toml`) |
| **Development Environment** | `jupyter 1.1.1` (`notebook 7.6.6`), IntelliJ IDEA `.idea/`, `run_brandpulse.bat` | Interactive experimentation notebooks and local launch configuration |

---

## 4. System Architecture & Workflow

```mermaid
flowchart TD
    A["Synthetic Dataset<br/>data/texts.csv (120 records)"] --> B["Data Audit & Group-Split Check<br/>src/preprocessing.py"]
    B --> C["Negation-Preserving Cleaning & POS Lemmatization<br/>notebooks/01Preprocessingand_Classical.ipynb"]
    C --> D["Processed Dataset<br/>data/processed_texts.csv"]
    D --> E["Preserved Predefined Splits<br/>72 Train / 24 Validation / 24 Test"]

    E --> F1["TF-IDF Vectorizer (Train Only)<br/>vocab_size = 43"]
    E --> F2["Keras Tokenizer + Padding (Train Only)<br/>vocab_size_with_pad = 45, max_seq_len = 12"]

    F1 --> G1["Logistic Regression Classifier<br/>src/classical_model.py"]
    F2 --> G2["Embedding → LSTM → Dense Softmax<br/>src/lstm_model.py · notebooks/02DeepLearning_LSTM.ipynb"]

    G1 --> H["Validation Tuning & Single-Pass Test Evaluation<br/>Accuracy, Macro P/R/F1, Confusion Matrices"]
    G2 --> H

    H --> I["Saved Model & Evaluation Artifacts<br/>models/ & results/"]
    I --> J["Dashboard Backend Service<br/>src/dashboard_service.py"]
    J --> K["Streamlit Analytics Console<br/>app.py (Overview · Analyze Text & CSV · Model Comparison)"]
    K --> L["Sentiment Predictions, Probability Charts & CSV Exports"]
```

---

## 5. Dataset Information

- **Source File:** [`data/texts.csv`](data/texts.csv) | **Schema Reference:** [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md)
- **Processed File:** [`data/processed_texts.csv`](data/processed_texts.csv)
- **Origin & Scope:** Author-crafted synthetic sample texts designed for educational NLP pipeline demonstration. Not collected from the Twitter/X API.

### Schema (`DATA_DICTIONARY.md` & `data/texts.csv`)

| Column | Type | Example Value | Role |
| :--- | :--- | :--- | :--- |
| `text_id` | `str` | `T001` | Unique record identifier (`120` unique IDs; excluded from `X`) |
| `group_id` | `str` | `positive_0` | Wording template family (`30` groups × `4` paraphrases; excluded from `X`) |
| `text` | `str` | `The new update is useful.` | Raw synthetic social-media-style text |
| `label` | `str` | `positive` | Ground-truth target class (`positive`, `negative`, `neutral`) |
| `split` | `str` | `train` | Predefined split (`train`, `validation`, `test`; excluded from `X`) |

*(Additionally, `data/processed_texts.csv` appends `orig_char_len`, `orig_word_count`, `cleaned_text`, and `cleaned_word_count` without altering any original column.)*

### Dataset Distribution & Integrity Audit

| Partition | Records | Positive | Negative | Neutral | Disjoint `group_id` Count |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | **72** (`60.0%`) | 24 | 24 | 24 | 18 |
| **Validation** | **24** (`20.0%`) | 8 | 8 | 8 | 6 |
| **Test** | **24** (`20.0%`) | 8 | 8 | 8 | 6 |
| **Total Corpus** | **120** (`100.0%`) | **40** | **40** | **40** | **30** |

Verified quality checks from `audit_dataset()` in [`src/preprocessing.py`](src/preprocessing.py) and [`tests/test_preprocessing.py`](tests/test_preprocessing.py):
- **Missing values:** `0` across all 5 columns.
- **Duplicates:** `0` duplicate rows and `0` duplicate `text` strings.
- **Zero Group Leakage:** `0` `group_id` families span multiple splits; all `6` validation templates and `6` test templates are completely unseen during training.
- **Length Profile:** Raw character length spans `19–51` chars (mean `36.92`, median `38.0`), raw words span `3–9` (mean `6.47`), and `cleaned_word_count` spans `2–5` tokens (mean `3.78`).

---

## 6. Text Preprocessing Methodology

Implemented deterministically in [`src/preprocessing.py`](src/preprocessing.py) and demonstrated step-by-step in [`notebooks/01Preprocessingand_Classical.ipynb`](notebooks/01Preprocessingand_Classical.ipynb):

1. **Null Guard & Lowercasing:** Converts non-null values to string, lowercases, and strips leading/trailing whitespace.
2. **URL & Mention Removal:** Strips URLs (`https?://\S+|www\.\S+`) and user handles (`@\w+`).
3. **Hashtag Marker Handling:** Removes `#` while keeping the underlying hashtag word (e.g., `#CustomerCare` becomes `customercare`).
4. **Negation Contraction Expansion:** Rewrites contractions and common unpunctuated forms (`won't` -> `will not`, `can't`/`cannot` -> `can not`, `shan't` -> `shall not`, `ain't` -> `am not`, `([a-z]+)n't` -> `\1 not`, and typo variants such as `didnt` -> `did not`) before punctuation removal.
5. **Non-Alphabetic Cleanup & Whitespace Normalization:** Removes non-`[a-z\s]` characters and collapses repeated spaces.
6. **POS-Aware WordNet Lemmatization:** Applies `nltk.pos_tag` (`averaged_perceptron_tagger_eng`), maps Penn Treebank tags (`J` adjective, `V` verb, `R` adverb, `N` noun) to WordNet POS constants, and lemmatizes with `WordNetLemmatizer`.
7. **Negation-Preserving Stop-Word Removal:** Filters NLTK English `stopwords` **excluding** 12 negation cues (`no`, `nor`, `not`, `never`, `neither`, `none`, `nothing`, `nowhere`, `hardly`, `scarcely`, `barely`, `without`), checking both raw tokens and lemmas.

---

## 7. Model Development

Both models train exclusively on `cleaned_text` from the `72`-record training split, exclude `text_id`, `group_id`, `split`, and `label` from inputs, tune strictly on `validation` (`n = 24`), and use fixed `random_state = 42`. *(The starter lexicon heuristic [`baseline.py`](baseline.py) also remains unchanged for reference, scoring `1.0` macro-F1 on starter validation/test splits via handwritten template keywords.)*

### A. TF-IDF + Logistic Regression ([`src/classical_model.py`](src/classical_model.py))

- **Feature Extraction:** `TfidfVectorizer(lowercase=False, ngram_range=(1, 1), min_df=1, sublinear_tf=False)` fitted strictly on the `72` training texts (`idf_fitted_on = "train_only"`), yielding a **`43`-token vocabulary**.
- **Validation Selection:** Evaluated 5 `(ngram_range, min_df, alpha)` configurations; unigram TF-IDF (`ngram_range=(1, 1)`, `min_df=1`, `alpha=1.0`) achieved validation Macro F1 `0.4987` with the smallest vocabulary (`43` features vs. `77` or `131`).
- **Classifier Configuration:** `LogisticRegression(solver="auto", max_iter=1000, random_state=42, alpha=1.0)` over ordered classes `["negative", "neutral", "positive"]`.
- **Saved Artifacts:** [`models/tfidf_vectorizer.joblib`](models/tfidf_vectorizer.joblib), [`models/logistic_regression.joblib`](models/logistic_regression.joblib), [`results/classical_metrics.json`](results/classical_metrics.json), [`results/classical_predictions.csv`](results/classical_predictions.csv).

### B. LSTM Deep Learning Model ([`src/lstm_model.py`](src/lstm_model.py))

- **Tokenization & Padding:** `Tokenizer(oov_token="<UNK>", lower=False)` fitted on training texts only (`<UNK>` index = `1`, `vocab_size_with_pad = 45`), followed by `pad_sequences(..., maxlen=12, padding="post", truncating="post")`.
- **Network Architecture (`brandpulse_lstm_16_lr003`, `2,883` trainable parameters):**
  - `Input(shape=(12,), dtype="int32")`
  - `Embedding(input_dim=45, output_dim=16, mask_zero=False)`
  - `LSTM(units=16, dropout=0.2)` (unidirectional)
  - `Dense(units=3, activation="softmax")`
- **Training & Early Stopping:** Compiled with `Adam(learning_rate=0.003)` and `sparse_categorical_crossentropy`, trained with `batch_size=8` up to `40` epochs with `EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)`. Across 4 candidate architectures evaluated on validation loss/F1, `lstm_16_lr003` was selected, stopping at epoch `13` and restoring **`best_epoch = 7`** (`best_val_loss = 0.9876`).
- **Saved Artifacts:** [`models/lstm_model.keras`](models/lstm_model.keras), [`models/lstm_tokenizer.json`](models/lstm_tokenizer.json), [`models/lstm_config.json`](models/lstm_config.json), [`results/lstm_metrics.json`](results/lstm_metrics.json), [`results/lstm_predictions.csv`](results/lstm_predictions.csv).

### Classical NLP vs. Deep Learning Approach

TF-IDF + Logistic Regression converts each text into a fixed bag-of-words vector weighted by inverse document frequency, learning linear per-word log-odds weights well suited to tiny tabular text counts. By contrast, the LSTM maps token sequences through learned dense embeddings and recurrent hidden state transitions—an architecture built to model word order over thousands of samples, which struggles when trained on only 72 short texts (`18` templates) and tested on unseen wording.

---

## 8. Model Comparison & Evaluation

Metrics loaded directly from [`results/model_comparison.csv`](results/model_comparison.csv) across the preserved `train` (`72`), `validation` (`24`), and `test` (`24`) splits:

### Test Split Summary (`n = 24`)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-score |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** | `0.5000` | **`0.6000`** | `0.5000` | **`0.4987`** |
| **TensorFlow/Keras LSTM** | `0.5000` | `0.4667` | `0.5000` | `0.4127` |

### Complete Split Comparison (`Train / Validation / Test`)

| Model | Split | N | Accuracy | Macro Precision | Macro Recall | Macro F1-score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** | Train | 72 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **TF-IDF + Logistic Regression** | Validation | 24 | 0.5000 | 0.6000 | 0.5000 | **0.4987** |
| **TF-IDF + Logistic Regression** | Test | 24 | 0.5000 | **0.6000** | 0.5000 | **0.4987** |
| **TensorFlow/Keras LSTM** | Train | 72 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **TensorFlow/Keras LSTM** | Validation | 24 | 0.5000 | 0.4667 | 0.5000 | 0.4127 |
| **TensorFlow/Keras LSTM** | Test | 24 | 0.5000 | 0.4667 | 0.5000 | 0.4127 |

**Evaluation Takeaways:**
- **Winner on Test Macro F1:** **TF-IDF + Logistic Regression performed better than the LSTM** on the held-out test split (`0.4987` vs. `0.4127` Macro F1; `0.6000` vs. `0.4667` Macro Precision), while both models tied at `0.5000` Accuracy (`12/24` correct) and `0.5000` Macro Recall.
- **Why Both Scores Are Modest (`0.50` Accuracy):** Because validation and test `group_id` families were intentionally isolated from training, held-out templates contain domain keywords completely absent from training (`billing`, `search`, `export`, `helpful`, `irrelevant`, `slow`). Both models overfit the `72`-record training split (`1.0000` train accuracy). On unseen tokens, LSTM routes words to `<UNK>` (`1`) and loses class resolution on `neutral`, whereas TF-IDF + Logistic Regression preserves partial `neutral` separation (`neutral` F1 = `0.3077` vs. `0.0000`).
- **Scope Constraint:** A 120-record synthetic dataset with `8` samples per class in validation and test provides limited statistical power; these results demonstrate pipeline discipline and small-sample overfitting behavior rather than production accuracy.

<div align="center">

![Model Comparison Bar Chart](results/model_comparison_chart.png)

</div>

---

## 9. Confusion Matrix Analysis

All confusion matrices follow the fixed row/column label order **`["negative", "neutral", "positive"]`**, where **rows represent True Sentiment** and **columns represent Predicted Sentiment** (`n = 24` total per split, `8` per class). Diagonal entries represent correct classifications; off-diagonal entries show misclassifications.

### Logistic Regression — Validation & Test Confusion Matrices

On both Validation (`n = 24`) and Test (`n = 24`), TF-IDF + Logistic Regression produced the matrix `[[6, 2, 0], [6, 2, 0], [3, 1, 4]]` (`12/24` correct):

| True \ Predicted | Negative | Neutral | Positive | Support | Class F1 (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Negative** | **6** | 2 | 0 | 8 | `0.5217` (`P=0.4000, R=0.7500`) |
| **Neutral** | 6 | **2** | 0 | 8 | `0.3077` (`P=0.4000, R=0.2500`) |
| **Positive** | 3 | 1 | **4** | 8 | `0.6667` (`P=1.0000, R=0.5000`) |

### LSTM — Validation & Test Confusion Matrices

On both Validation (`n = 24`) and Test (`n = 24`), the TensorFlow/Keras LSTM produced the matrix `[[8, 0, 0], [8, 0, 0], [4, 0, 4]]` (`12/24` correct):

| True \ Predicted | Negative | Neutral | Positive | Support | Class F1 (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Negative** | **8** | 0 | 0 | 8 | `0.5714` (`P=0.4000, R=1.0000`) |
| **Neutral** | 8 | **0** | 0 | 8 | `0.0000` (`P=0.0000, R=0.0000`) |
| **Positive** | 4 | 0 | **4** | 8 | `0.6667` (`P=1.0000, R=0.5000`) |

**Key Matrix Observations:**
- Both models achieve **`1.0000` Positive Precision** (zero `negative` or `neutral` records misclassified as `positive`), while predicting `4/8` (`50%`) of true `positive` records accurately.
- The dominant error mode in both models is **predicting `negative` on unseen held-out texts**: Logistic Regression misclassifies `6` neutral and `3` positive texts as `negative`, while the LSTM collapses **all `8` neutral texts** (`0/8` neutral recall) and `4` positive texts into `negative`.

| Logistic Regression (Validation) | Logistic Regression (Test) |
| :---: | :---: |
| ![Classical Validation Confusion Matrix](results/classical_confusion_matrix_validation.png) | ![Classical Test Confusion Matrix](results/classical_confusion_matrix_test.png) |

| TensorFlow/Keras LSTM (Validation) | TensorFlow/Keras LSTM (Test) |
| :---: | :---: |
| ![LSTM Validation Confusion Matrix](results/lstm_confusion_matrix_validation.png) | ![LSTM Test Confusion Matrix](results/lstm_confusion_matrix_test.png) |

---

## 10. Streamlit Application Features

Built in [`app.py`](app.py) on top of [`src/dashboard_service.py`](src/dashboard_service.py) with a dark-navy/blue/cyan visual theme defined in [`.streamlit/config.toml`](.streamlit/config.toml) and custom CSS. Sidebar controls include page navigation (`Overview`, `Analyze Text & CSV`, `Model Comparison`), saved model selector (`TF-IDF + Logistic Regression` or `TensorFlow/Keras LSTM`), synthetic replay scope (`All Synthetic Texts (120)` or `Holdout Splits: Validation + Test (48)`), a `1–24` hour replay slider with **Reset 24h** / **Next +4h** buttons, and the approved BrandPulse AI logo.

### A. Overview
- **Branding & Mode Indicator:** Displays `BRANDPULSE AI - ANALYTICS CONSOLE`, icon badge, and an explicit `SYNTHETIC REPLAY MODE · NO LIVE X/TWITTER API` status pill.
- **KPI Summary Row:** Displays Replayed Synthetic Texts count/window alongside Predicted Positive, Neutral, and Negative shares and counts.
- **Visualizations:** Three top-row Plotly charts—**Sentiment Analysis** bar chart (predicted counts), **24-Hour Sentiment Trend (Simulated Replay)** spline area chart with glowing peak markers, and **Sentiment Distribution** donut chart (`%` share).
- **Simulated Feed & Quick Preview:** Replays saved model predictions from `data/texts.csv` with deterministic simulated timestamps in a sortable table alongside a one-click **Quick Prediction Preview** card showing predicted label, confidence, cleaned text, and horizontal class probability bar chart.

### B. Analyze Text & CSV
- **Interactive Sentiment Inference (Both Saved Models):** Includes five quick-load test prompt buttons (from the project brief/dataset), free-form `text_area`, **Analyze Text** button, and displays the resulting **Preprocessed Text** (`cleaned_text`) banner.
- **Side-by-Side Model Cards:** Simultaneously scores the input through **TF-IDF + Logistic Regression** and **TensorFlow/Keras LSTM**, showing sentiment pill badges, exact confidence percentages, horizontal Plotly class probability charts, and padded LSTM token IDs (`max_len=12`, `<UNK>=1`). Handles empty or noise-only inputs with clear warnings.
- **Batch CSV Prediction:** Accepts `.csv` files with a `text` column (or single-column CSV), preprocesses and scores valid rows with both models, flags empty/noise-only rows (`invalid/empty`), renders an interactive preview table, and provides a **Download Predictions CSV** button (`brandpulse_batch_predictions.csv`).

### C. Model Comparison
- **Dataset Summary (Synthetic Corpus):** Four dark-navy KPI cards showing `Total dataset` (`120 synthetic texts`), `Training samples` (`72`), `Validation samples` (`24`), and `Test samples` (`24`) with explicit synthetic data disclosure.
- **Classical NLP vs. Deep Learning Performance Report:** Displays the complete `results/model_comparison.csv` dataframe, `baseline.py` reference caption, and a grouped Plotly bar chart of test metrics.
- **Confusion Matrices (Classical vs. LSTM):** Interactive radio toggle (`Test Split (n = 24)` / `Validation Split (n = 24)`) displaying side-by-side Plotly heatmaps with high-contrast cell values.
- **LSTM Training & Validation Curves & Findings:** Side-by-side Plotly **Loss Curve** and **Accuracy Curve** marking `Best Epoch 7` (`EarlyStopping` patience `6`, restored from `13` epochs ran), followed by **Empirical Findings & Dataset Limits** and the **Scope Notice**.

---

## 11. Application Screenshots

The following screenshots were captured directly from the live running Streamlit application at `http://localhost:8501` without modifying model outputs or UI logic:

### Overview Dashboard
Displays the BrandPulse AI sidebar branding, simulated replay controls, KPI cards, 24-hour sentiment trend spline, sentiment distribution charts, simulated incoming feed table, and quick prediction preview.

![BrandPulse AI Overview](screenshots/overview.png)

### Analyze Text & CSV – Single-Text Inference
Demonstrates real-time side-by-side classification on `"The dashboard is broken and keeps crashing."`, displaying the cleaned text (`dashboard break keep crash`), Classical (`Negative`, `81.07%`) and LSTM (`Negative`, `79.55%`) predictions, horizontal probability bars, and padded LSTM token sequence IDs.

![BrandPulse AI Analyze Text and CSV](screenshots/analyze-text-csv.png)

### Analyze Text & CSV – Batch CSV Processing
Demonstrates uploading a multi-row CSV containing valid texts alongside a URL-only row (`https://t.co/onlylink`), batch scoring via both saved models, skipped-row diagnostics, preview table, and CSV download button.

![BrandPulse AI Batch CSV Analysis](screenshots/csv-analysis.png)

### Model Comparison Page
Displays the Dataset Summary (`120 synthetic texts`, `72` train / `24` validation / `24` test), saved model comparison table and grouped bar chart, side-by-side Test Split confusion matrices, LSTM training/validation learning curves, and empirical dataset limits.

![BrandPulse AI Model Comparison](screenshots/model-comparison.png)

---

## 12. Installation & Local Execution

Developed and verified on **Python `3.13.5`** (`Windows`).

1. **Clone the repository:**
   ```bash
   git clone https://github.com/misbba/BrandPulse-AI.git
   cd BrandPulse-AI
   ```

2. **Navigate and create/activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source .venv/bin/activate
   ```
   *(Note on Windows paths: if `MAX_PATH` limits affect TensorFlow wheel extraction inside deep project paths, place the virtual environment at a short path such as `C:\venvs\brandpulse`.)*

3. **Install verified dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

4. **Launch the Streamlit Analytics Console:**
   ```bash
   python -m streamlit run app.py --server.port 8501
   ```
   Open **`http://localhost:8501`** in your browser.
   *(Windows launcher alternative: double-click [`run_brandpulse.bat`](run_brandpulse.bat) or run the preconfigured `BrandPulse AI – Streamlit` configuration in IntelliJ IDEA via `.idea/`.)*

5. **Optional – Run notebooks or starter baseline:**
   - Starter keyword baseline: `python baseline.py`
   - Notebooks: open [`notebooks/01Preprocessingand_Classical.ipynb`](notebooks/01Preprocessingand_Classical.ipynb) and [`notebooks/02DeepLearning_LSTM.ipynb`](notebooks/02DeepLearning_LSTM.ipynb) with Jupyter Notebook.

---

## 13. Project Folder Structure

```text
sentiment-analysis-twitter-nlp/
├── .idea/                              # IntelliJ IDEA project SDK & Streamlit run configuration
├── .streamlit/
│   └── config.toml                     # Dark navy (#060E1A) & electric blue (#2589FF) UI theme
├── assets/
│   ├── brandpulse_icon.png             # Compact square brand icon (header & browser favicon)
│   └── brandpulse_logo.png             # Approved BrandPulse AI full banner logo
├── data/
│   ├── texts.csv                       # Original 120-record synthetic corpus (72/24/24 splits)
│   └── processed_texts.csv             # Audited & cleaned text corpus preserving splits/labels
├── models/
│   ├── tfidf_vectorizer.joblib         # Train-only TF-IDF vectorizer (vocab_size = 43)
│   ├── logistic_regression.joblib      # Trained Logistic Regression classifier
│   ├── lstm_model.keras                # Best-epoch Keras LSTM model (2,883 params)
│   ├── lstm_tokenizer.json             # Train-only Keras word index with <UNK>=1
│   └── lstm_config.json                # Sequence length (12), class map & architecture metadata
├── notebooks/
│   ├── 01Preprocessingand_Classical.ipynb  # Data audit, cleaning, train-only EDA & Logistic Regression
│   └── 02DeepLearning_LSTM.ipynb           # Tokenizer, LSTM training, evaluation & model comparison
├── results/
│   ├── classical_confusion_matrix_test.png
│   ├── classical_confusion_matrix_validation.png
│   ├── classical_metrics.json          # Classical metrics, tuning trials & confusion matrices
│   ├── classical_predictions.csv       # Classical model predictions & probabilities (all 120 rows)
│   ├── lstm_confusion_matrix_test.png
│   ├── lstm_confusion_matrix_validation.png
│   ├── lstm_metrics.json               # LSTM history, trials, reports & confusion matrices
│   ├── lstm_predictions.csv            # LSTM predictions & probabilities (all 120 rows)
│   ├── lstm_training_curves.png        # Loss & accuracy curves across 13 epochs (best epoch 7)
│   ├── model_comparison.csv            # Unified train/validation/test metric summary table
│   ├── model_comparison.json           # JSON comparison summary + test confusion matrices
│   └── model_comparison_chart.png      # Grouped bar chart comparing Classical vs. LSTM
├── screenshots/
│   ├── overview.png                    # Overview dashboard screenshot
│   ├── analyze-text-csv.png            # Single-text inference & probability chart screenshot
│   ├── csv-analysis.png                # Batch CSV prediction & export table screenshot
│   └── model-comparison.png            # Model comparison, confusion matrices & curves screenshot
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                # Dataset audit, negation expansion, POS lemmatization
│   ├── classical_model.py              # TF-IDF + Logistic Regression & dark confusion matrix plotter
│   ├── lstm_model.py                   # Keras LSTM pipeline, early stopping & comparison builders
│   └── dashboard_service.py            # Artifact loading, single/CSV inference & simulated replay
├── tests/
│   ├── test_preprocessing.py           # Noise removal, negation survival & split/group audit tests
│   ├── test_classical_model.py         # Classical leakage check, artifact reload & sample tests
│   ├── test_lstm_model.py              # Train-only tokenizer, padding & deterministic reload tests
│   └── test_dashboard_service.py       # Bundle-metric parity, input validation & replay feed tests
├── app.py                              # Main 3-page BrandPulse AI Streamlit Analytics Console
├── baseline.py                         # Starter standard-library lexicon baseline script
├── DATA_DICTIONARY.md                  # Raw dataset schema and leakage rules
├── metrics.json                        # Starter baseline.py output metrics
├── predictions.csv                     # Starter baseline.py output predictions
├── requirements.txt                    # Pinned verified Python dependencies
├── run_brandpulse.bat                  # Windows convenience launcher using configured venv
└── README.md                           # Project documentation (this file)
```

---

## 14. Testing & Verification

All verification modules reside in [`tests/`](tests/) and have been executed and verified using Python `3.13.5`:

- **[`tests/test_preprocessing.py`](tests/test_preprocessing.py):** Verifies URL/mention/hashtag stripping, explicit and contracted negation retention (`not`, `no`, `never`), `120`-record balance (`40/40/40`), `0` missing/duplicate entries, `0` cross-split `group_id` overlap, and deterministic preprocessing.
- **[`tests/test_classical_model.py`](tests/test_classical_model.py):** Confirms strict `72 / 24 / 24` splits, proves TF-IDF vocabulary comes strictly from training text (confirming unseen validation/test words such as `billing`, `search`, `export`, `helpful`, `irrelevant`, `slow` are excluded), verifies artifact persistence/reloading, and checks valid class probability outputs.
- **[`tests/test_lstm_model.py`](tests/test_lstm_model.py):** Confirms train-only tokenizer fitting (`<UNK>` index = `1`, unseen holdout terms absent from `word_index`), consistent `(N, 12)` padding shapes, exact reproducibility (`np.allclose` at `1e-5`) between reloaded `.keras` predictions and `results/lstm_predictions.csv`, and single-text inference checks.
- **[`tests/test_dashboard_service.py`](tests/test_dashboard_service.py):** Verifies bundle metrics match saved JSON/CSV files identically, validates empty/URL-only input handling, checks batch CSV valid/skipped row accounting, and confirms deterministic `120`-row and `48`-row simulated replay outputs.

*(Syntax compilation via `py_compile` across `app.py`, `src/`, and `tests/`, plus Streamlit `AppTest` verification across all three pages, were also completed prior to documentation finalization.)*

---

## 15. Limitations & Future Improvements

### Current Limitations
- **Small Synthetic Dataset:** With `120` templated records (`72` train / `24` val / `24` test), neither classifier has enough linguistic diversity to generalize broadly.
- **No Live Twitter/X API Integration:** The Overview feed replays static saved predictions from `data/texts.csv` with deterministic simulated timestamps.
- **Modest Holdout Generalization:** Both models score `0.5000` test accuracy (`0.4987` Logistic Regression vs. `0.4127` LSTM Macro F1), overfitting training vocabulary and misclassifying unseen wording (`neutral` recall = `0.0000` on LSTM and `0.2500` on Logistic Regression).
- **Negation Sensitivity Under Small Vocab:** Because negation terms did not occur with full contextual coverage across the 18 training templates, held-out negated phrases (e.g., `"The new update is not useful."`) can still be dominated by unigram training weights (`"new"`, `"update"`, `"useful"`) or `<UNK>` mapping.

### Potential Future Improvements *(Not Yet Implemented)*
- **Larger Real-World Social Corpus:** Train and evaluate on thousands of labeled tweets across diverse domains and sarcasm/negation patterns.
- **Subword / Pretrained Contextual Embeddings:** Fine-tune pretrained transformer encoders or pretrained embeddings (e.g., GloVe / FastText) to reduce out-of-vocabulary collapse from unseen domain terms.
- **N-Gram & Negation-Scope Features:** Incorporate bigrams/trigrams (`not_useful`) or calibrated ensemble scoring when backed by larger training sets.
- **Live Streaming Connector & Production Monitoring:** Optionally connect an authorized social data pipeline alongside request rate limits and cloud telemetry monitoring.

---

## 16. Project Information

- **Project Name:** BrandPulse AI – Sentiment Analysis on Twitter Data (NLP)
- **Program Context:** Persevex Artificial Intelligence Internship Project
- **Deployment Platform:** Streamlit Community Cloud
- **Live Application:** [Launch BrandPulse AI](https://brandpulse-ai-b7dapsdbdwxbcchjujvrhi.streamlit.app/)
- **GitHub Repository:** [BrandPulse AI](https://github.com/misbba/BrandPulse-AI)
