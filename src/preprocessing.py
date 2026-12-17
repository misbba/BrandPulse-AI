"""Data audit and negation-preserving text preprocessing for BrandPulse AI."""

from __future__ import annotations

import os
import re
import stat
import sys
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import nltk
from nltk import pathsec
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

REQUIRED_NLTK_RESOURCES: tuple[tuple[str, str], ...] = (
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
)

# Preserve negation cues because standard English stop-word lists drop words like "not" and "no".
NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "nor",
        "not",
        "never",
        "neither",
        "none",
        "nothing",
        "nowhere",
        "hardly",
        "scarcely",
        "barely",
        "without",
    }
)

# Expand negation contractions before stripping punctuation so "n't" is not lost or mangled.
NEGATION_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwon['’]?t\b"), "will not"),
    (re.compile(r"\bcan['’]?t\b"), "can not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bshan['’]?t\b"), "shall not"),
    (re.compile(r"\bain['’]?t\b"), "am not"),
    (re.compile(r"\b([a-z]+)n['’]t\b"), r"\1 not"),
    (
        re.compile(
            r"\b(is|are|was|were|do|does|did|have|has|had|could|would|should|might|must|need)nt\b"
        ),
        r"\1 not",
    ),
)

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")

# WordNet POS string constants ("a", "v", "r", "n") avoid triggering NLTK's lazy
# corpus loader at module import time before ensure_nltk_resources() runs.
WORDNET_POS_MAP: dict[str, str] = {
    "J": "a",
    "V": "v",
    "R": "r",
    "N": "n",
}

EXPECTED_COLUMNS: tuple[str, ...] = ("text_id", "group_id", "text", "label", "split")

_VERIFIED_NLTK_PATHS: tuple[str, ...] | None = None
_PRIVATE_NLTK_DIR: str | None = None


def _register_nltk_path(path: str | Path | None, *, prepend: bool = True) -> None:
    """Register an existing NLTK data directory on nltk.data.path if missing."""
    if not path:
        return
    try:
        resolved = os.path.realpath(str(path))
    except OSError:
        resolved = str(Path(path))
    if not os.path.isdir(resolved):
        return
    existing = {os.path.realpath(str(p)) for p in nltk.data.path if isinstance(p, str)}
    if resolved in existing:
        return
    if prepend:
        nltk.data.path.insert(0, resolved)
    else:
        nltk.data.path.append(resolved)


def _find_nltk_resource(resource_path: str) -> str | None:
    """Locate an installed NLTK resource in unpacked or zipped archive form."""
    for candidate in (resource_path, f"{resource_path}.zip"):
        try:
            return str(nltk.data.find(candidate))
        except (LookupError, zipfile.BadZipFile):
            continue
    return None


def _is_writable_dir(path: str | Path) -> bool:
    """Return True if path exists and allows creating and deleting files."""
    dir_str = str(path)
    try:
        if not os.path.isdir(dir_str):
            return False
        with tempfile.NamedTemporaryFile(dir=dir_str, prefix=".nltk_probe_", delete=True):
            pass
        return True
    except OSError:
        return False


def _verify_private_nltk_dir(path: str | Path) -> str:
    """Verify directory ownership, owner-only permissions, and writability."""
    raw_path = str(path)
    if os.path.islink(raw_path):
        raise PermissionError(
            f"Refusing symlinked NLTK download directory: '{raw_path}'."
        )

    resolved = os.path.realpath(raw_path)
    try:
        st = os.lstat(resolved)
    except OSError as exc:
        raise RuntimeError(
            f"Cannot inspect private NLTK directory '{resolved}': {exc}"
        ) from exc

    if not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"NLTK download path '{resolved}' is not a directory.")

    if os.name == "posix":
        current_uid = os.geteuid()
        if st.st_uid != current_uid:
            raise PermissionError(
                f"Private NLTK directory '{resolved}' is owned by uid {st.st_uid}, "
                f"expected current process uid {current_uid}."
            )
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise PermissionError(
                f"Private NLTK directory '{resolved}' must not be group- or world-writable "
                f"(mode {oct(stat.S_IMODE(st.st_mode))})."
            )
        if stat.S_IMODE(st.st_mode) != 0o700:
            raise PermissionError(
                f"Private NLTK directory '{resolved}' must have owner-only 0o700 permissions "
                f"(found {oct(stat.S_IMODE(st.st_mode))})."
            )

    if not pathsec.is_private_dir(resolved):
        raise PermissionError(
            f"NLTK pathsec security check rejected download directory '{resolved}'."
        )

    if not _is_writable_dir(resolved):
        raise RuntimeError(
            f"Private NLTK directory '{resolved}' is not writable by the current process."
        )

    return resolved


def _ensure_private_nltk_dir() -> str:
    """Return a verified, owner-private runtime directory for NLTK downloads."""
    global _PRIVATE_NLTK_DIR

    if _PRIVATE_NLTK_DIR is not None and os.path.isdir(_PRIVATE_NLTK_DIR):
        verified = _verify_private_nltk_dir(_PRIVATE_NLTK_DIR)
        _register_nltk_path(verified, prepend=True)
        return verified

    # Create a dedicated runtime temp dir instead of ~/nltk_data, which container
    # environments like Streamlit Cloud can expose with shared permissions.
    created = tempfile.mkdtemp(prefix="brandpulse_nltk_")
    resolved = os.path.realpath(created)
    try:
        os.chmod(resolved, stat.S_IRWXU)  # Restrict to 0o700 (owner rwx only).
        verified = _verify_private_nltk_dir(resolved)
    except Exception:
        try:
            os.rmdir(resolved)
        except OSError:
            pass
        raise

    _register_nltk_path(verified, prepend=True)
    _PRIVATE_NLTK_DIR = verified
    return verified


def ensure_nltk_resources() -> None:
    """Verify required NLTK corpora/taggers exist locally, downloading any missing ones."""
    global _VERIFIED_NLTK_PATHS

    _register_nltk_path(os.path.join(sys.prefix, "nltk_data"), prepend=True)
    _register_nltk_path(os.environ.get("NLTK_DATA"), prepend=True)
    if _PRIVATE_NLTK_DIR:
        _register_nltk_path(_PRIVATE_NLTK_DIR, prepend=True)

    current_paths = tuple(nltk.data.path)
    if _VERIFIED_NLTK_PATHS == current_paths:
        return

    missing = [
        (resource_path, package_name)
        for resource_path, package_name in REQUIRED_NLTK_RESOURCES
        if _find_nltk_resource(resource_path) is None
    ]
    if not missing:
        _VERIFIED_NLTK_PATHS = tuple(nltk.data.path)
        return

    download_dir = _ensure_private_nltk_dir()
    for resource_path, package_name in missing:
        try:
            ok = nltk.download(
                package_name,
                download_dir=download_dir,
                quiet=True,
                raise_on_error=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download required NLTK resource '{package_name}' "
                f"({resource_path}) into '{download_dir}': {exc}"
            ) from exc

        if not ok:
            raise RuntimeError(
                f"NLTK downloader reported failure for resource '{package_name}' "
                f"({resource_path}) using directory '{download_dir}'."
            )

        if _find_nltk_resource(resource_path) is None:
            raise RuntimeError(
                f"NLTK resource '{package_name}' ({resource_path}) was downloaded into "
                f"'{download_dir}' but remains unavailable on nltk.data.path={nltk.data.path}."
            )

    _VERIFIED_NLTK_PATHS = tuple(nltk.data.path)


@lru_cache(maxsize=1)
def _get_stopwords() -> frozenset[str]:
    """Return English stop words excluding negation terms."""
    ensure_nltk_resources()
    return frozenset(stopwords.words("english")) - NEGATION_WORDS


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer:
    """Return cached WordNetLemmatizer instance."""
    ensure_nltk_resources()
    return WordNetLemmatizer()


def _to_wordnet_pos(treebank_tag: str) -> str:
    """Map Penn Treebank POS tags to WordNet POS constants."""
    return WORDNET_POS_MAP.get(treebank_tag[:1], "n")


def _normalize_text_base(text: Any) -> dict[str, str]:
    """Run lowercase normalization, URL/mention/hashtag/noise removal, and negation expansion."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        raw = ""
    else:
        raw = str(text)

    lowered = raw.lower().strip()
    no_urls = URL_PATTERN.sub(" ", lowered)
    no_mentions = MENTION_PATTERN.sub(" ", no_urls)
    # Remove only the '#' marker so sentiment-bearing words inside hashtags remain intact.
    no_hash_symbol = HASHTAG_PATTERN.sub("", no_mentions)

    negation_expanded = no_hash_symbol
    for pattern, replacement in NEGATION_CONTRACTIONS:
        negation_expanded = pattern.sub(replacement, negation_expanded)

    alpha_only = NON_ALPHA_PATTERN.sub(" ", negation_expanded)
    normalized = WHITESPACE_PATTERN.sub(" ", alpha_only).strip()

    return {
        "original": raw,
        "lowercased_and_noise_stripped": WHITESPACE_PATTERN.sub(" ", no_hash_symbol).strip(),
        "negation_normalized": normalized,
    }


def clean_text_steps(text: Any) -> dict[str, str]:
    """Clean text and return intermediate stage strings for auditing and demonstration."""
    stages = _normalize_text_base(text)
    normalized = stages["negation_normalized"]
    if not normalized:
        return {**stages, "lemmatized_all": "", "cleaned": ""}

    ensure_nltk_resources()
    stop_words = _get_stopwords()
    lemmatizer = _get_lemmatizer()

    tokens = normalized.split()
    tagged_tokens = nltk.pos_tag(tokens)

    lemmatized_all: list[str] = []
    filtered_tokens: list[str] = []
    for token, pos_tag in tagged_tokens:
        lemma = lemmatizer.lemmatize(token, pos=_to_wordnet_pos(pos_tag))
        lemmatized_all.append(lemma)
        if token in stop_words or lemma in stop_words:
            continue
        filtered_tokens.append(lemma)

    return {
        **stages,
        "lemmatized_all": " ".join(lemmatized_all),
        "cleaned": " ".join(filtered_tokens),
    }


def clean_text(text: Any) -> str:
    """Clean and lemmatize a social-media text while preserving negation cues."""
    return clean_text_steps(text)["cleaned"]


def audit_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute structural, balance, duplicate, length, and split-leakage audit metrics."""
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    char_lens = df["text"].astype(str).str.len()
    word_counts = df["text"].astype(str).str.split().str.len()
    group_sizes = df.groupby("group_id").size()
    group_split_counts = df.groupby("group_id")["split"].nunique()

    split_x_label = (
        pd.crosstab(df["split"], df["label"])
        .reindex(index=["train", "validation", "test"], columns=["positive", "negative", "neutral"], fill_value=0)
        .to_dict(orient="index")
    )

    return {
        "total_records": int(len(df)),
        "columns": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(val) for col, val in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_texts": int(df["text"].duplicated().sum()),
        "unique_text_ids": int(df["text_id"].nunique()),
        "unique_group_ids": int(df["group_id"].nunique()),
        "group_size_distribution": {int(k): int(v) for k, v in group_sizes.value_counts().items()},
        "groups_spanning_multiple_splits": int((group_split_counts > 1).sum()),
        "label_distribution": {str(k): int(v) for k, v in df["label"].value_counts().items()},
        "split_distribution": {str(k): int(v) for k, v in df["split"].value_counts().items()},
        "split_x_label": {str(sp): {str(lbl): int(cnt) for lbl, cnt in row.items()} for sp, row in split_x_label.items()},
        "char_length_stats": {
            "min": int(char_lens.min()),
            "max": int(char_lens.max()),
            "mean": round(float(char_lens.mean()), 2),
            "median": float(char_lens.median()),
        },
        "word_count_stats": {
            "min": int(word_counts.min()),
            "max": int(word_counts.max()),
            "mean": round(float(word_counts.mean()), 2),
            "median": float(word_counts.median()),
        },
    }


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Create a processed DataFrame while keeping original records, labels, groups, and splits intact."""
    processed = df.copy()
    processed["orig_char_len"] = processed["text"].astype(str).str.len()
    processed["orig_word_count"] = processed["text"].astype(str).str.split().str.len()
    processed["cleaned_text"] = processed["text"].apply(clean_text)
    processed["cleaned_word_count"] = processed["cleaned_text"].str.split().str.len()

    verify_processed_integrity(df, processed)
    return processed


def verify_processed_integrity(original_df: pd.DataFrame, processed_df: pd.DataFrame) -> None:
    """Verify row count, IDs, group IDs, labels, splits, and non-empty cleaned text."""
    if len(original_df) != len(processed_df):
        raise ValueError(f"Row count mismatch: {len(original_df)} vs {len(processed_df)}")

    for col in ("text_id", "group_id", "text", "label", "split"):
        if not original_df[col].equals(processed_df[col]):
            raise ValueError(f"Column '{col}' was altered during preprocessing")

    if int((processed_df["cleaned_text"].str.strip() == "").sum()) > 0:
        raise ValueError("Preprocessing produced empty cleaned_text rows")


def run_preprocessing_pipeline(
    input_path: str | Path, output_path: str | Path
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV, audit integrity, preprocess text, and save processed CSV separately."""
    input_file = Path(input_path)
    output_file = Path(output_path)

    raw_df = pd.read_csv(input_file)
    audit = audit_dataset(raw_df)
    processed_df = preprocess_dataframe(raw_df)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(output_file, index=False)
    return processed_df, audit
