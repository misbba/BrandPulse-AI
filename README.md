# Sentiment Analysis on Social-Media-Style Text

## Compact scope
120 synthetic short texts, balanced across positive/negative/neutral sentiment. Texts are authored examples, not downloaded tweets. There is no image or live social-media integration.

## Tasks
1. Preserve negation during cleaning; removing 'not' can reverse meaning. Audit class counts and duplicate families.
2. Run the lexicon baseline then fit TF-IDF + logistic regression. Vocabulary, IDF and classifier must fit training only.
3. Implement an optional small embedding + LSTM model in PyTorch/TensorFlow; pad sequences and use an UNK token. Small templated data is for mechanics only, not robust deep-learning training.
4. Compare macro F1, per-class precision/recall and confusion matrices. Inspect neutral versus subjective wording. Add your own adversarial negation/sarcasm examples without changing the test set.
5. Make an optional local dashboard that reads a CSV/text input. Do not label local replay as a live Twitter feed.

## Splits
72 train, 24 validation, 24 test texts. Wording groups remain in one split. Test templates are unseen, but the domain is narrow and synthetic. Exclude IDs/group_id/split/label from X. Tune on validation and report test once. No account credentials or external API is needed.
## Dataset substitution
This pack uses original synthetic teaching data instead of the named external dataset in the project brief. It supports a compact learning exercise, not the original dataset's scale or empirical claims. Optional model packages may require internet to install. No model weights or real user records are bundled.


## Setup and submission
Extract the ZIP. Python 3.10+ is sufficient for `python baseline.py`, which produces predictions and evaluation metrics locally. Starter code is intentionally a baseline: complete the modeling and analysis tasks yourself. Optional packages: `python -m pip install -r requirements.txt`. Submit runnable code/notebook, prediction CSV, validation/test metrics and a short error analysis. No cloud account, paid API or instructor files are needed.

All records are synthetic educational examples. The compact data supports baseline exercises, not production validation, claimed ROI or large-model training. Original data/code/text are released under CC0 1.0; dependencies retain their own licenses.
