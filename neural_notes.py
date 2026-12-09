"""
Neural Notes: find which instruments are playing in a recording and when
each one is active, comparing k-NN and an MLP on VGGish features (IRMAS).

Usage:
    python neural_notes.py                     # train (or reuse weights), then test
    python neural_notes.py --weights saved     # only use saved weights
    python neural_notes.py --weights retrain   # always retrain
    python neural_notes.py timeline song.wav   # instrument timeline for a file
    python neural_notes.py explain "poses-14"  # why a clip got its prediction

Setup: pip install torch librosa soundfile resampy scikit-learn pandas joblib matplotlib
Tip: set DEBUG_LIMIT = 50 to test feature extraction on a few files first.
"""

import os
import re
import glob
import argparse
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score
)

# ==========================================
# CONFIGURATION
# ==========================================

# IRMAS testing set (multi-label clips). Folder names must include
# Part1/Part2/Part3, since that decides the split.
MULTI_LABEL_PATH = "IRMAS-TestingData"

# "parts": Part3 is the test set; Parts 1-2 are split into train/val.
# "grouped": one random split of all clips, keeping each song together.
SPLIT_MODE = "parts"
TRAIN_VAL_PARTS = ["Part1", "Part2"]
TEST_PARTS = ["Part3"]
VAL_FRACTION = 0.2        # share of train/val recordings used for validation
TEST_FRACTION = 0.2       # only used when SPLIT_MODE = "grouped"

# Also train on IRMAS's single-label set (label in each file name). It adds
# many songs with rare instruments; val and test stay multi-label.
USE_SINGLE_LABEL_DATA = True
SINGLE_LABEL_PATH = "IRMAS-TrainingData"

# Windows
SAMPLE_RATE = 16000       # VGGish expects 16 kHz mono
WINDOW_SECONDS = 0.96     # fixed by VGGish
HOP_SECONDS = 0.48        # must divide 0.96 evenly: 0.96, 0.48, 0.32, 0.24
FEATURE_COUNT = 128
FEATURE_COLUMNS = [f"feature_{i+1}" for i in range(FEATURE_COUNT)]

# Timeline settings
SMOOTH_WINDOWS = 5           # median filter length (5 x 0.48 s = about 2.4 s)
MAX_GAP_SECONDS = 1.0        # bridge gaps up to this long
MIN_DURATION_SECONDS = 1.0   # drop detections shorter than this
DEMO_CLIPS = 3               # test clips to draw timelines for after training

# "auto" reuses saved weights if settings match, "saved" only loads them,
# "retrain" always retrains. --weights on the command line overrides this.
WEIGHTS_MODE = "auto"

# Options tried during tuning (picked on validation)
POOLING_OPTIONS = ["mean", "p75", "max"]   # window scores -> clip score
THRESHOLD_SCHEMES = ["shared", "per-instrument"]   # chosen by held-out F1

# Also tune thresholds on out-of-fold scores for the multi-label training
# clips: many more rare-instrument examples than validation alone.
OUT_OF_FOLD_THRESHOLDS = True
THRESHOLD_FOLDS = 3

# An instrument needs this many different songs to get its own threshold;
# otherwise it uses the median of the others.
MIN_THRESHOLD_RECORDINGS = 8

# Thresholds to try. Low values are included because models trained on
# single-label clips give secondary instruments low scores.
THRESHOLD_CANDIDATES = np.array([0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20,
                                 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55,
                                 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90])

FEATURE_DIR = "features"
MODEL_DIR = "models"
RESULTS_DIR = "results"
TIMELINE_DIR = os.path.join(RESULTS_DIR, "timelines")

RANDOM_STATE = 42
DEBUG_LIMIT = None           # e.g. 50 to test extraction on a few files

INSTRUMENT_NAMES = {
    "cel": "cello",
    "cla": "clarinet",
    "flu": "flute",
    "gac": "acoustic guitar",
    "gel": "electric guitar",
    "org": "organ",
    "pia": "piano",
    "sax": "saxophone",
    "tru": "trumpet",
    "vio": "violin",
    "voi": "voice",
}
CLASSES = sorted(INSTRUMENT_NAMES)

MODEL_TAGS = {"k-NN": "knn", "MLP": "mlp"}

if round(WINDOW_SECONDS * SAMPLE_RATE) % round(HOP_SECONDS * SAMPLE_RATE):
    raise ValueError("HOP_SECONDS must divide 0.96 evenly (0.96, 0.48, ...)")


# ==========================================
# 1. FIND AUDIO FILES AND LABELS
# ==========================================

def load_multi_label_files():
    """Find the multi-label clips; each .wav has a .txt listing its instruments."""

    files, labels = [], []
    pattern = os.path.join(MULTI_LABEL_PATH, "**", "*.wav")

    for wav in sorted(glob.glob(pattern, recursive=True)):
        txt = os.path.splitext(wav)[0] + ".txt"

        if not os.path.exists(txt):
            print("No label file for", wav, "(skipped)")
            continue

        with open(txt) as handle:
            codes = {line.strip() for line in handle if line.strip()}

        unknown = codes - set(CLASSES)
        if unknown:
            print(f"Unknown labels {unknown} in {txt} (ignored)")
        codes &= set(CLASSES)

        if codes:
            files.append(wav)
            labels.append(";".join(sorted(codes)))

    if not files:
        raise FileNotFoundError(
            f"No labeled .wav files found under {MULTI_LABEL_PATH}. "
            "Check MULTI_LABEL_PATH."
        )

    print("Multi-label clips found:", len(files))
    return files, labels


def instrument_from_filename(path):
    """The label is the first bracketed tag: '[cla][jaz_blu]0123__2.wav' -> 'cla'.
    Later tags are genre/drums ([cla] there means classical, not clarinet)."""

    match = re.search(r"\[([a-z]{3})\]", os.path.basename(path))
    return match.group(1) if match else None


def load_single_label_files():
    """Find the single-label clips; the label comes from each file name."""

    files, labels = [], []
    pattern = os.path.join(SINGLE_LABEL_PATH, "**", "*.wav")

    for file in sorted(glob.glob(pattern, recursive=True)):
        label = instrument_from_filename(file)
        if label not in INSTRUMENT_NAMES:
            folder = os.path.basename(os.path.dirname(file))
            label = folder if folder in INSTRUMENT_NAMES else None
        if label is None:
            print("No instrument label found for", file, "(skipped)")
            continue
        files.append(file)
        labels.append(label)

    if not files:
        raise FileNotFoundError(
            f"No labeled .wav files found under {SINGLE_LABEL_PATH}."
        )

    print("Single-label clips found:", len(files))
    return files, labels


def clip_part(path):
    """Which testing part (Part1/2/3) a clip is in, from its folder path."""

    match = re.search(r"part\s*(\d+)", os.path.dirname(path), flags=re.I)
    return f"Part{match.group(1)}" if match else "unknown"


def recording_key(path, source):
    """The song a clip was cut from, so all its excerpts stay in one split.
    e.g. '(02) dont kill the whale-4' -> '(02) dont kill the whale'."""

    stem = os.path.splitext(os.path.basename(path))[0]
    if source == "multi":
        return "song:" + re.sub(r"-\d+$", "", stem).strip()
    return "rec:" + re.sub(r"__\d+$", "", stem)


# ==========================================
# 2. VGGISH
# ==========================================

_vggish_model = None


def load_vggish_model():
    """Load the pretrained VGGish model (PyTorch port)."""

    import torch

    model = torch.hub.load("harritaylor/torchvggish", "vggish")
    model.eval()
    return model


def get_vggish():
    """Load VGGish once, the first time it's needed."""

    global _vggish_model
    if _vggish_model is None:
        _vggish_model = load_vggish_model()
    return _vggish_model


def embed_waveform(audio, model, hop_seconds=HOP_SECONDS):
    """Turn audio into VGGish vectors for 0.96 s windows, one every hop_seconds.
    VGGish only makes back-to-back windows, so shifted copies fill the gaps."""

    import torch

    window = round(WINDOW_SECONDS * SAMPLE_RATE)
    hop = round(hop_seconds * SAMPLE_RATE)

    vectors, starts = [], []
    for offset in range(0, window, hop):
        segment = audio[offset:]
        if len(segment) < window:
            continue

        with torch.no_grad():
            embedding = model.forward(segment, SAMPLE_RATE)

        # One window comes back as shape (128,), so make it 2-D
        embedding = np.atleast_2d(
            embedding.detach().cpu().numpy().astype(np.float32)
        )
        vectors.append(embedding)
        starts.append(offset / SAMPLE_RATE
                      + np.arange(len(embedding)) * WINDOW_SECONDS)

    if not vectors:
        raise ValueError("audio is shorter than one 0.96 s window")

    vectors = np.vstack(vectors)
    starts = np.concatenate(starts)
    order = np.argsort(starts, kind="stable")
    return vectors[order], starts[order]


def VGGish(audio_file, model):
    """Load an audio file at 16 kHz mono; return (vectors, window start times)."""

    import librosa

    audio, _ = librosa.load(audio_file, sr=SAMPLE_RATE, mono=True)
    return embed_waveform(audio, model)


# ==========================================
# 3. EXTRACT AND CACHE WINDOW FEATURES
# ==========================================

def extract_features(files, labels, output_path, model):
    """Run VGGish on every file and save one row per window to a CSV.
    Failed files are logged; nothing is saved if every file fails."""

    rows = []
    failed = []

    for index, (file, label) in enumerate(zip(files, labels), start=1):

        try:
            vectors, starts = VGGish(file, model)
            if vectors.shape[1] != FEATURE_COUNT:
                raise ValueError(f"unexpected shape {vectors.shape}")

        except Exception as error:
            failed.append(file)
            print("Error processing:", file)
            print("   ", error)
            continue

        for window, (start, vector) in enumerate(zip(starts, vectors)):
            rows.append([file, label, window, round(float(start), 3),
                         *vector])

        if index % 100 == 0:
            print(f"Processed {index}/{len(files)} files")

    print(f"{len(failed)} of {len(files)} files failed.")

    if failed:
        log_path = output_path.replace(".csv", "_failed.txt")
        with open(log_path, "w") as handle:
            handle.write("\n".join(failed))
        print("Failed file list saved to", log_path)

    if not rows:
        raise RuntimeError(
            "No embeddings were extracted, so nothing was saved. "
            "Fix the errors above and rerun."
        )

    df = pd.DataFrame(
        rows,
        columns=["filename", "labels", "window", "start_time",
                 *FEATURE_COLUMNS]
    )

    # Write to a temp file first so a crash can't leave a half-written CSV
    temp_path = output_path + ".tmp"
    df.to_csv(temp_path, index=False, float_format="%.6g")
    os.replace(temp_path, output_path)

    print(f"Saved {len(df)} windows from {df['filename'].nunique()} clips "
          f"to {output_path}")
    return df


def get_features(source):
    """Load cached window features, or extract them if there's no cache yet.
    The hop is in the file name, so changing it never reuses old features."""

    hop_ms = round(HOP_SECONDS * 1000)
    suffix = "_debug" if DEBUG_LIMIT else ""
    path = os.path.join(FEATURE_DIR,
                        f"irmas_{source}_hop{hop_ms}ms{suffix}.csv")

    if os.path.exists(path):

        problem = f"{path} is empty or incomplete. Delete it and rerun."
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            raise RuntimeError(problem)

        needed = ["filename", "labels", "window", "start_time",
                  *FEATURE_COLUMNS]
        if len(df) == 0 or any(c not in df.columns for c in needed):
            raise RuntimeError(problem)

        print(f"Loaded {len(df)} {source}-label windows from {path}")

    else:
        print(f"\nExtracting {source}-label features...")

        if source == "multi":
            files, labels = load_multi_label_files()
        else:
            files, labels = load_single_label_files()

        if DEBUG_LIMIT:
            rng = np.random.default_rng(RANDOM_STATE)
            keep = sorted(rng.choice(len(files),
                                     size=min(DEBUG_LIMIT, len(files)),
                                     replace=False))
            files = [files[i] for i in keep]
            labels = [labels[i] for i in keep]
            print(f"DEBUG: using {len(files)} random files")

        df = extract_features(files, labels, path, get_vggish())

    df = df.copy()   # consolidate columns before adding one (avoids a pandas warning)
    df["source"] = source
    return df


# ==========================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

def label_matrix(label_strings):
    """Turn 'pia;voi' strings into a 0/1 matrix, one column per instrument."""

    binarizer = MultiLabelBinarizer(classes=CLASSES)
    return binarizer.fit_transform(pd.Series(label_strings).str.split(";"))


def grouped_split(index, groups, fraction):
    """Split clips so about `fraction` of the songs land in the first group."""

    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction,
                                 random_state=RANDOM_STATE)
    rest, chosen = next(splitter.split(np.zeros(len(index)), groups=groups))
    return index[chosen], index[rest]


def assign_splits(frames, verbose=True):
    """Put every clip in train, val or test, keeping each song in one split."""

    clips = frames.drop_duplicates("filename")[
        ["filename", "labels", "source"]
    ].reset_index(drop=True)
    clips["group"] = [recording_key(f, s)
                      for f, s in zip(clips["filename"], clips["source"])]
    clips["part"] = np.where(clips["source"] == "multi",
                             clips["filename"].map(clip_part), "single")
    clips["split"] = None

    multi = clips["source"] == "multi"

    if SPLIT_MODE == "parts":
        unknown = multi & (clips["part"] == "unknown")
        if unknown.any():
            print(f"WARNING: {unknown.sum()} clips have no Part number in "
                  f"their folder path and are ignored, e.g. "
                  f"{clips.loc[unknown, 'filename'].iloc[0]}")

        is_test = multi & clips["part"].isin(TEST_PARTS)
        pool = multi & clips["part"].isin(TRAIN_VAL_PARTS)

        overlap = set(clips.loc[pool, "group"]) & set(clips.loc[is_test,
                                                                "group"])
        if overlap:
            dropped = pool & clips["group"].isin(overlap)
            print(f"WARNING: {len(overlap)} recordings have excerpts in both "
                  f"{TRAIN_VAL_PARTS} and {TEST_PARTS}; dropped their "
                  f"{dropped.sum()} train/val clips so the test set stays "
                  "unseen.")
            pool &= ~dropped

        test_index = clips.index[is_test]
        pool_index = clips.index[pool]

    elif SPLIT_MODE == "grouped":
        multi_index = clips.index[multi]
        test_index, pool_index = grouped_split(
            multi_index, clips.loc[multi_index, "group"], TEST_FRACTION
        )

    else:
        raise ValueError(f"Unknown SPLIT_MODE: {SPLIT_MODE}")

    if len(test_index) == 0 or len(pool_index) == 0:
        raise RuntimeError(
            f"Empty split: {len(pool_index)} train/val clips, "
            f"{len(test_index)} test clips. Check MULTI_LABEL_PATH and the "
            "Part folder names."
        )

    val_index, train_index = grouped_split(
        pool_index, clips.loc[pool_index, "group"], VAL_FRACTION
    )

    clips.loc[train_index, "split"] = "train"
    clips.loc[val_index, "split"] = "val"
    clips.loc[test_index, "split"] = "test"
    clips.loc[clips["source"] == "single", "split"] = "train"

    clips = clips[clips["split"].notna()]
    if verbose:
        describe_splits(clips, frames)
    return clips


def describe_splits(clips, frames):
    """Print split sizes and how many clips and songs each instrument has."""

    windows = frames.groupby("filename").size()
    order = ["train", "val", "test"]

    summary = pd.DataFrame({
        split: {
            "clips": (clips["split"] == split).sum(),
            "recordings": clips.loc[clips["split"] == split,
                                    "group"].nunique(),
            "windows": windows[clips.loc[clips["split"] == split,
                                         "filename"]].sum(),
        }
        for split in order
    })
    print("\n===== DATA SPLIT (each recording in one split only) =====")
    print(summary.to_string())

    # Count songs, not just clips: 30 clips cut from 2 songs only teach 2 songs
    parts = {
        "train single": clips[(clips["split"] == "train")
                              & (clips["source"] == "single")],
        "train multi": clips[(clips["split"] == "train")
                             & (clips["source"] == "multi")],
        "val": clips[clips["split"] == "val"],
        "test": clips[clips["split"] == "test"],
    }
    columns = {}
    for label, part in parts.items():
        if part.empty:
            continue
        Y = label_matrix(part["labels"])
        columns[f"{label} clips"] = Y.sum(axis=0)
        columns[f"{label} recs"] = recordings_per_instrument(
            Y, part["group"].to_numpy()
        )
    coverage = pd.DataFrame(columns,
                            index=[INSTRUMENT_NAMES[c] for c in CLASSES])
    print("\nClips and distinct recordings (recs) containing each instrument:")
    print(coverage.to_string())

    missing = coverage[(coverage["val clips"] == 0)
                       | (coverage["test clips"] == 0)]
    if len(missing):
        print("WARNING: no validation or test clips for:",
              ", ".join(missing.index))

    multi_train = coverage.get("train multi recs")
    single_train = coverage.get("train single recs", 0)
    if multi_train is not None:
        thin = coverage.index[(multi_train + single_train) < 5]
        if len(thin):
            print("WARNING: fewer than 5 training recordings for:",
                  ", ".join(thin), "- expect poor results for these.")


def split_arrays(frames, clips, split):
    """Features (X), labels (Y) and info (meta) for one split, sorted by time."""

    names = clips.loc[clips["split"] == split, "filename"]
    part = (frames[frames["filename"].isin(names)]
            .sort_values(["filename", "window"], kind="stable")
            .reset_index(drop=True))

    X = part[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    Y = label_matrix(part["labels"])
    meta = part[["filename", "labels", "start_time", "source"]].copy()
    meta["group"] = part["filename"].map(
        clips.set_index("filename")["group"]
    ).to_numpy()
    return X, Y, meta


# ==========================================
# 5. MODELS
# ==========================================

def build_models():
    """The k-NN and MLP pipelines (scaler + model) and the settings to try.
    'balance' means oversampling rare instruments; it's tuned like the rest."""

    knn = Pipeline([
        ("scale", StandardScaler()),
        ("model", KNeighborsClassifier()),
    ])
    knn_grid = {
        "model__n_neighbors": [5, 15, 25, 45],
        "model__weights": ["uniform", "distance"],
        "balance": [False, True],
    }

    # Early stopping is tried both ways: on multi-label data it can stop
    # training too early, so validation decides
    mlp = Pipeline([
        ("scale", StandardScaler()),
        ("model", MLPClassifier(
            activation="relu",
            max_iter=150,
            random_state=RANDOM_STATE,
        )),
    ])
    mlp_grid = {
        # One layer size keeps tuning fast; add (128,) back if you have time
        "model__hidden_layer_sizes": [(256, 128)],
        "model__alpha": [1e-3, 1e-2],
        "model__early_stopping": [True, False],
        "balance": [False, True],
    }

    return {
        "k-NN": (knn, knn_grid),
        "MLP": (mlp, mlp_grid),
    }


def oversample_rare(X, Y):
    """Repeat windows of rare instruments so common ones don't drown them out.
    A square-root factor keeps the rarest from being copied too often."""

    counts = Y.sum(axis=0).astype(float)
    factor = np.sqrt(counts.max() / np.where(counts > 0, counts, np.inf))
    row_factor = (Y * factor).max(axis=1)
    repeats = np.clip(np.rint(row_factor), 1, None).astype(int)
    index = np.repeat(np.arange(len(X)), repeats)
    return X[index], Y[index]


def positive_proba(model, X):
    """Probability that each instrument is present, shape (rows, 11).
    k-NN returns one array per instrument, so its 'present' columns are stacked."""

    probabilities = model.predict_proba(X)

    if isinstance(probabilities, list):
        columns = []
        for p, classes in zip(probabilities, model.classes_):
            classes = list(classes)
            columns.append(p[:, classes.index(1)] if 1 in classes
                           else np.zeros(len(X)))
        return np.column_stack(columns)

    return probabilities


# ==========================================
# 6. POOLING, THRESHOLDS, SMOOTHING
# ==========================================

def middle_of_best(values):
    """Index of the middle of the tied best scores, so ties don't always
    pick the lowest (most trigger-happy) threshold."""

    values = np.asarray(values, dtype=float)
    best = np.flatnonzero(values >= values.max() - 1e-9)
    return best[len(best) // 2]


def recordings_per_instrument(truth, groups):
    """How many different songs contain each instrument."""

    groups = np.asarray(groups)
    return np.array([len(set(groups[truth[:, j] == 1]))
                     for j in range(truth.shape[1])])


def pool_clips(window_scores, meta, how):
    """Combine window scores into one score per instrument per clip
    ('mean', 'max' or a percentile like 'p75'), plus each clip's labels."""

    scores = pd.DataFrame(window_scores, columns=CLASSES)
    scores["filename"] = meta["filename"].to_numpy()
    grouped = scores.groupby("filename", sort=False)[CLASSES]

    if how == "mean":
        pooled = grouped.mean()
    elif how == "max":
        pooled = grouped.max()
    elif re.fullmatch(r"p\d{1,2}", how):
        pooled = grouped.quantile(int(how[1:]) / 100)
    else:
        raise ValueError(f"Unknown pooling: {how}")

    truth = meta.groupby("filename", sort=False)["labels"].first()
    return pooled.to_numpy(), label_matrix(truth.loc[pooled.index]), \
        pooled.index


def scores_to_labels(scores, thresholds, force_top):
    """Mark instruments whose score clears their threshold. With force_top,
    the strongest is always included, since every clip has at least one."""

    thresholds = np.broadcast_to(np.asarray(thresholds, dtype=float),
                                 (scores.shape[1],))
    predicted = (scores >= thresholds).astype(int)
    if force_top:
        top = (scores / thresholds).argmax(axis=1)
        predicted[np.arange(len(scores)), top] = 1
    return predicted


def f1_per_instrument(truth, predicted):
    """F1 for each instrument column (a quick version without sklearn)."""

    truth, predicted = truth.astype(bool), predicted.astype(bool)
    tp = (truth & predicted).sum(axis=0)
    fp = (~truth & predicted).sum(axis=0)
    fn = (truth & ~predicted).sum(axis=0)
    denominator = 2 * tp + fp + fn
    return np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 0.0)


def fit_thresholds(scheme, scores, truth, groups, force_top):
    """'shared' = one threshold for all instruments, 'per-instrument' = one each.
    Instruments in too few songs fall back to the median of the others."""

    if scheme == "shared":
        f1s = [f1_score(truth, scores_to_labels(scores, t, force_top),
                        average="macro", zero_division=0)
               for t in THRESHOLD_CANDIDATES]
        return np.full(len(CLASSES),
                       THRESHOLD_CANDIDATES[middle_of_best(f1s)], dtype=float)

    if scheme == "per-instrument":
        table = np.array([f1_per_instrument(truth, scores >= t)
                          for t in THRESHOLD_CANDIDATES])
        best = np.array([THRESHOLD_CANDIDATES[middle_of_best(table[:, j])]
                         for j in range(table.shape[1])], dtype=float)
        enough = (recordings_per_instrument(truth, groups)
                  >= MIN_THRESHOLD_RECORDINGS)
        if not enough.any():
            return fit_thresholds("shared", scores, truth, groups, force_top)
        best[~enough] = np.median(best[enough])
        return best

    raise ValueError(f"Unknown threshold scheme: {scheme}")


def pick_thresholds(scores, truth, groups, force_top):
    """Pick shared vs per-instrument thresholds on held-out halves (by song),
    then fit the winner on everything. Returns (scheme, thresholds, F1)."""

    groups = np.asarray(groups)
    halves = list(GroupKFold(n_splits=2).split(scores, truth, groups))
    held_out = {}

    for scheme in THRESHOLD_SCHEMES:
        f1s = []
        for fit_idx, score_idx in halves:
            t = fit_thresholds(scheme, scores[fit_idx], truth[fit_idx],
                               groups[fit_idx], force_top)
            predicted = scores_to_labels(scores[score_idx], t, force_top)
            f1s.append(f1_score(truth[score_idx], predicted,
                                average="macro", zero_division=0))
        held_out[scheme] = float(np.mean(f1s))

    scheme = max(held_out, key=held_out.get)
    return scheme, fit_thresholds(scheme, scores, truth, groups, force_top), \
        held_out[scheme]


def smooth(scores, size):
    """Median filter over time, so one-window blips and gaps disappear."""

    if size <= 1 or len(scores) < 2:
        return scores

    from scipy.ndimage import median_filter
    return median_filter(scores, size=(size, 1), mode="nearest")


def smooth_by_clip(window_scores, meta, size):
    """Smooth each clip on its own (rows must be sorted by clip and time)."""

    smoothed = np.empty_like(window_scores)
    for _, idx in meta.groupby("filename", sort=False).indices.items():
        smoothed[idx] = smooth(window_scores[idx], size)
    return smoothed


# ==========================================
# 7. TUNE ON VALIDATION, EVALUATE ON TEST
# ==========================================

def describe_params(params):
    return ", ".join(f"{k.replace('model__', '')}={v}"
                     for k, v in params.items())


def tune(name, pipeline, grid, train, val):
    """Try every setting and pooling; keep the best by held-out validation F1.
    Then set the final clip and timeline thresholds."""

    X_train, Y_train, meta_train = train
    X_val, Y_val, meta_val = val
    clip_groups = meta_val.groupby("filename", sort=False)["group"].first()

    print(f"\n----- Tuning {name} on validation -----")
    best = None

    for setting in ParameterGrid(grid):
        setting = dict(setting)
        balance = setting.pop("balance", False)
        X_fit, Y_fit = (oversample_rare(X_train, Y_train) if balance
                        else (X_train, Y_train))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = clone(pipeline).set_params(**setting).fit(X_fit, Y_fit)

        window_scores = positive_proba(model, X_val)
        setting_best = None

        for pooling in POOLING_OPTIONS:
            clip_scores, clip_truth, clip_names = pool_clips(
                window_scores, meta_val, pooling
            )
            scheme, thresholds, macro_f1 = pick_thresholds(
                clip_scores, clip_truth, clip_groups.loc[clip_names].to_numpy(),
                force_top=True
            )

            if setting_best is None or macro_f1 > setting_best[1]:
                setting_best = (pooling, macro_f1, scheme)

            if best is None or macro_f1 > best["val_macro_f1"]:
                best = {
                    "name": name,
                    "model": model,
                    "params": {**setting, "balance": balance},
                    "setting": setting,
                    "balance": balance,
                    "pooling": pooling,
                    "threshold_scheme": scheme,
                    "clip_thresholds": thresholds,
                    "val_macro_f1": macro_f1,
                    "val_window_scores": window_scores,
                }

        label = describe_params({**setting, "balance": balance})
        print(f"  {label:<70} val macro F1 {setting_best[1]:.4f} "
              f"({setting_best[0]} pooling, {setting_best[2]} thresholds)")

    print(f"Best: {describe_params(best['params'])}, {best['pooling']} "
          f"pooling")

    # Final thresholds: validation clips plus out-of-fold training clips
    pool_scores, pool_Y, pool_meta = [best["val_window_scores"]], [Y_val], \
        [meta_val]

    is_multi = (meta_train["source"] == "multi").to_numpy()
    if OUT_OF_FOLD_THRESHOLDS and is_multi.any():
        print(f"Scoring {meta_train.loc[is_multi, 'filename'].nunique()} "
              f"multi-label training clips out-of-fold "
              f"({THRESHOLD_FOLDS} folds) for threshold tuning...")
        oof = out_of_fold_scores(pipeline, best["setting"], best["balance"],
                                 X_train, Y_train,
                                 meta_train["group"].to_numpy(), is_multi)
        pool_scores.append(oof[is_multi])
        pool_Y.append(Y_train[is_multi])
        pool_meta.append(meta_train[is_multi])

    scores_all = np.vstack(pool_scores)
    Y_all = np.vstack(pool_Y)
    meta_all = pd.concat(pool_meta, ignore_index=True)

    clip_scores, clip_truth, clip_names = pool_clips(scores_all, meta_all,
                                                     best["pooling"])
    clip_recordings = (meta_all.groupby("filename", sort=False)["group"]
                       .first().loc[clip_names].to_numpy())
    best["threshold_scheme"], best["clip_thresholds"], _ = pick_thresholds(
        clip_scores, clip_truth, clip_recordings, force_top=True
    )

    smoothed = smooth_by_clip(scores_all, meta_all, SMOOTH_WINDOWS)
    best["window_threshold_scheme"], best["window_thresholds"], _ = \
        pick_thresholds(smoothed, Y_all, meta_all["group"].to_numpy(),
                        force_top=False)
    del best["val_window_scores"]

    recordings = recordings_per_instrument(clip_truth, clip_recordings)
    own = (best["threshold_scheme"] == "per-instrument") & \
        (recordings >= MIN_THRESHOLD_RECORDINGS)
    summary = pd.DataFrame({
        "clips": clip_truth.sum(axis=0),
        "recordings": recordings,
        "own threshold": np.where(own, "yes", "median"
                                  if best["threshold_scheme"] ==
                                  "per-instrument" else "shared"),
        "clip threshold": best["clip_thresholds"],
        "window threshold": best["window_thresholds"],
    }, index=[INSTRUMENT_NAMES[c] for c in CLASSES])
    print(f"Thresholds tuned on {len(clip_names)} multi-label clips "
          f"({best['threshold_scheme']} thresholds; timeline: "
          f"{best['window_threshold_scheme']}):")
    print(summary.to_string())
    best["threshold_clips"] = len(clip_names)
    return best


def out_of_fold_scores(pipeline, setting, balance, X, Y, groups, needed):
    """Score the `needed` rows with models that never saw their song."""

    oof = np.zeros(Y.shape, dtype=float)
    folds = GroupKFold(n_splits=THRESHOLD_FOLDS).split(X, Y, groups)

    for fit_idx, held_idx in folds:
        held_idx = held_idx[needed[held_idx]]
        if len(held_idx) == 0:
            continue
        X_fit, Y_fit = X[fit_idx], Y[fit_idx]
        if balance:
            X_fit, Y_fit = oversample_rare(X_fit, Y_fit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = clone(pipeline).set_params(**setting).fit(X_fit, Y_fit)
        oof[held_idx] = positive_proba(model, X[held_idx])

    return oof


def evaluate(bundle, test):
    """Score a model on the test clips and save its per-window probabilities."""

    X_test, Y_test, meta_test = test
    name = bundle["name"]

    window_scores = positive_proba(bundle["model"], X_test)
    clip_scores, clip_truth, clip_names = pool_clips(window_scores, meta_test,
                                                     bundle["pooling"])
    predicted = scores_to_labels(clip_scores, bundle["clip_thresholds"],
                                 force_top=True)

    metrics = {
        "precision": precision_score(clip_truth, predicted, average="macro",
                                     zero_division=0),
        "recall": recall_score(clip_truth, predicted, average="macro",
                               zero_division=0),
        "macro_f1": f1_score(clip_truth, predicted, average="macro",
                             zero_division=0),
        "micro_f1": f1_score(clip_truth, predicted, average="micro",
                             zero_division=0),
        "avg_annotated": clip_truth.sum(axis=1).mean(),
        "avg_predicted": predicted.sum(axis=1).mean(),
    }

    # Window-level F1 (approximate: each window uses its clip's labels)
    smoothed = smooth_by_clip(window_scores, meta_test,
                              bundle["smooth_windows"])
    window_predicted = (smoothed >= bundle["window_thresholds"]).astype(int)
    metrics["window_macro_f1"] = f1_score(Y_test, window_predicted,
                                          average="macro", zero_division=0)

    print(f"\n===== {name}: TEST ({len(clip_names)} clips) =====")
    print(f"Macro precision {metrics['precision']:.4f} | "
          f"macro recall {metrics['recall']:.4f} | "
          f"macro F1 {metrics['macro_f1']:.4f} | "
          f"micro F1 {metrics['micro_f1']:.4f}")
    print(f"Instruments per clip: annotated {metrics['avg_annotated']:.2f}, "
          f"predicted {metrics['avg_predicted']:.2f}")
    print(f"Window-level macro F1 after smoothing (approx.): "
          f"{metrics['window_macro_f1']:.4f}")
    print(classification_report(
        clip_truth,
        predicted,
        target_names=[INSTRUMENT_NAMES[c] for c in CLASSES],
        zero_division=0
    ))

    # Which instruments are over- or under-predicted
    counts = pd.DataFrame({
        "annotated": clip_truth.sum(axis=0),
        "predicted": predicted.sum(axis=0),
        "correct": (clip_truth & predicted).sum(axis=0),
        "threshold": np.round(bundle["clip_thresholds"], 2),
    }, index=[INSTRUMENT_NAMES[c] for c in CLASSES])
    counts["predicted / annotated"] = np.round(
        counts["predicted"] / counts["annotated"].replace(0, np.nan), 2
    )
    print("Test clips per instrument (ratio > 1 = over-predicted, "
          "< 1 = under-predicted):")
    print(counts.to_string())

    # Per-window probabilities for every test clip
    table = meta_test.copy()
    for j, code in enumerate(CLASSES):
        table[INSTRUMENT_NAMES[code]] = np.round(window_scores[:, j], 4)
    table.to_csv(os.path.join(RESULTS_DIR,
                              f"test_window_scores_{MODEL_TAGS[name]}.csv"),
                 index=False)

    return metrics


# ==========================================
# 8. SAVED WEIGHTS
# ==========================================

BUNDLE_VERSION = 3


def bundle_path(name_or_tag):
    tag = MODEL_TAGS.get(name_or_tag, name_or_tag)
    return os.path.join(MODEL_DIR, f"instrumentGuesser_{tag}.pkl")


def config_fingerprint():
    """Settings that affect training; saved weights are reused only if they match.
    Timeline gap/length settings are left out so you can change them freely."""

    models = {name: (repr(sorted(grid.items())), repr(pipeline))
              for name, (pipeline, grid) in build_models().items()}
    return {
        "features": (WINDOW_SECONDS, HOP_SECONDS, FEATURE_COUNT, SAMPLE_RATE),
        "classes": CLASSES,
        "single_label": USE_SINGLE_LABEL_DATA,
        "split": (SPLIT_MODE, TRAIN_VAL_PARTS, TEST_PARTS, VAL_FRACTION,
                  TEST_FRACTION, RANDOM_STATE),
        "tuning": (POOLING_OPTIONS, THRESHOLD_SCHEMES, SMOOTH_WINDOWS,
                   OUT_OF_FOLD_THRESHOLDS, THRESHOLD_FOLDS,
                   MIN_THRESHOLD_RECORDINGS, tuple(THRESHOLD_CANDIDATES)),
        "models": models,
    }


def split_signature(clips):
    """Clip name -> split, used to check saved weights match the current split."""

    return dict(zip(clips["filename"].map(os.path.basename), clips["split"]))


def make_bundle(best, clips):
    """Pack the model, thresholds and settings into one object to save."""

    return {
        "version": BUNDLE_VERSION,
        "name": best["name"],
        "model": best["model"],
        "params": best["params"],
        "pooling": best["pooling"],
        "threshold_scheme": best["threshold_scheme"],
        "window_threshold_scheme": best["window_threshold_scheme"],
        "classes": CLASSES,
        "clip_thresholds": best["clip_thresholds"],
        "window_thresholds": best["window_thresholds"],
        "val_macro_f1": best["val_macro_f1"],
        "threshold_clips": best.get("threshold_clips"),
        "window_seconds": WINDOW_SECONDS,
        "hop_seconds": HOP_SECONDS,
        "smooth_windows": SMOOTH_WINDOWS,
        "config": config_fingerprint(),
        "splits": split_signature(clips),
    }


def load_bundle(path):
    """Load saved weights, or return None and the reason they can't be used."""

    if not os.path.exists(path):
        return None, "no saved weights found"
    try:
        bundle = joblib.load(path)
    except Exception as error:
        return None, f"the file could not be loaded ({error})"
    if not isinstance(bundle, dict) or bundle.get("version") != BUNDLE_VERSION:
        return None, "they were made by an older version of this script"
    return bundle, "ok"


def load_matching_bundle(name, clips):
    """Saved weights for a model, only if they match the current settings and split."""

    bundle, reason = load_bundle(bundle_path(name))
    if bundle is None:
        return None, reason
    if bundle["config"] != config_fingerprint():
        return None, "settings in this script have changed since they were saved"
    if bundle["splits"] != split_signature(clips):
        return None, "the train/validation/test split has changed"
    return bundle, "ok"


# ==========================================
# 9. instrumentGuesser: TIMELINES
# ==========================================

def window_spans(starts, bundle):
    """The time each window stands for (its center +/- half a hop), so
    neighboring windows tile the timeline without overlapping."""

    centers = starts + bundle["window_seconds"] / 2
    lo = centers - bundle["hop_seconds"] / 2
    hi = centers + bundle["hop_seconds"] / 2
    lo[0] = starts[0]
    hi[-1] = starts[-1] + bundle["window_seconds"]
    return lo, hi


def merge_detections(lo, hi, active, max_gap, min_duration):
    """Join active windows into intervals, bridge short gaps, drop short blips."""

    intervals = []
    for i in np.flatnonzero(active):
        if intervals and lo[i] - intervals[-1][1] <= max_gap + 1e-9:
            intervals[-1][1] = max(intervals[-1][1], hi[i])
        else:
            intervals.append([lo[i], hi[i]])
    return [(a, b) for a, b in intervals if b - a >= min_duration - 1e-9]


def timeline_from_scores(bundle, window_scores, starts):
    """Window probabilities -> smoothed scores and instrument intervals."""

    smoothed = smooth(window_scores, bundle["smooth_windows"])
    active = smoothed >= bundle["window_thresholds"]
    lo, hi = window_spans(starts, bundle)

    rows = []
    for j, code in enumerate(bundle["classes"]):
        for start, end in merge_detections(lo, hi, active[:, j],
                                           MAX_GAP_SECONDS,
                                           MIN_DURATION_SECONDS):
            rows.append({"instrument": INSTRUMENT_NAMES[code],
                         "start": round(float(start), 2),
                         "end": round(float(end), 2)})

    intervals = pd.DataFrame(rows, columns=["instrument", "start", "end"])
    intervals = intervals.sort_values(["start", "instrument"],
                                      ignore_index=True)
    return intervals, smoothed


def print_intervals(intervals):
    if intervals.empty:
        print("  (no instruments detected)")
    for row in intervals.itertuples():
        print(f"  {row.instrument}: {row.start:.1f}-{row.end:.1f} s")


def plot_timeline(title, starts, smoothed, intervals, bundle, out_path,
                  annotated=None):
    """Plot smoothed probabilities (top) and detected intervals (bottom),
    with each instrument's threshold on the right."""

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
    except ImportError:
        print("matplotlib is not installed, so no plot was drawn.")
        return

    text_primary, text_secondary = "#191919", "#666666"
    gridline, bar_color = "#e5e5e5", "#257de0"
    ramp = LinearSegmentedColormap.from_list(
        "blue_ramp",
        ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
         "#2370cd", "#1757ac", "#0e3d7e"]
    )

    names = [INSTRUMENT_NAMES[c] for c in bundle["classes"]]
    if annotated:
        tick_labels = [f"{n}  ✓" if c in annotated else n
                       for n, c in zip(names, bundle["classes"])]
    else:
        tick_labels = names
    rows = np.arange(len(names))
    thresholds = np.broadcast_to(bundle["window_thresholds"], (len(names),))

    lo, hi = window_spans(starts, bundle)
    edges = np.append(lo, hi[-1])

    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    fig.subplots_adjust(left=0.17, right=0.86, top=0.87, bottom=0.08,
                        hspace=0.32)

    mesh = top.pcolormesh(edges, np.arange(len(names) + 1), smoothed.T,
                          cmap=ramp, vmin=0, vmax=1, shading="flat")
    colorbar_axis = top.inset_axes([1.02, 0.0, 0.02, 1.0])
    colorbar = fig.colorbar(mesh, cax=colorbar_axis)
    colorbar.set_label("Probability", color=text_secondary)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=text_secondary, labelsize=8)
    top.set_yticks(rows + 0.5, tick_labels)
    top.set_ylim(len(names), 0)
    top.set_title("Smoothed probability per window", loc="left",
                  color=text_primary, fontsize=10)

    for row, name in enumerate(names):
        for interval in intervals[intervals["instrument"] == name].itertuples():
            bottom.barh(row, interval.end - interval.start,
                        left=interval.start, height=0.55, color=bar_color,
                        edgecolor="none")
        bottom.text(1.02, row, f"{thresholds[row]:.2f}", va="center",
                    ha="left", fontsize=8, color=text_secondary,
                    transform=bottom.get_yaxis_transform())
    bottom.text(1.02, -1.0, "threshold", va="center", ha="left", fontsize=8,
                color=text_secondary, transform=bottom.get_yaxis_transform())
    bottom.set_yticks(rows, tick_labels)
    bottom.set_ylim(len(names) - 0.5, -0.5)
    bottom.grid(axis="x", color=gridline, linewidth=0.8)
    bottom.set_axisbelow(True)
    bottom.set_xlim(edges[0], edges[-1])
    bottom.set_xlabel("Time (s)", color=text_secondary)
    bottom.set_title(
        f"Detected intervals (gaps up to {MAX_GAP_SECONDS} s bridged, "
        f"blips under {MIN_DURATION_SECONDS} s dropped)",
        loc="left", color=text_primary, fontsize=10
    )

    for axis in (top, bottom):
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(gridline)
        axis.tick_params(colors=text_secondary, labelsize=9)
        for label in axis.get_yticklabels():
            label.set_color(text_primary)

    subtitle = f"{bundle['name']} instrumentGuesser"
    if annotated:
        subtitle += "  |  ✓ = listed in the clip's annotation"
    fig.suptitle(title, x=0.02, y=0.975, ha="left", fontsize=12,
                 color=text_primary)
    fig.text(0.02, 0.928, subtitle, ha="left", fontsize=9,
             color=text_secondary)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def safe_name(text):
    """Make a string safe to use in a file name."""

    return re.sub(r"[^A-Za-z0-9 ._-]+", "", text).strip() or "audio"


def save_window_scores(starts, smoothed, bundle, path):
    table = pd.DataFrame({"start_time": starts,
                          "end_time": starts + bundle["window_seconds"]})
    for j, code in enumerate(bundle["classes"]):
        table[INSTRUMENT_NAMES[code]] = np.round(smoothed[:, j], 4)
    table.to_csv(path, index=False)


def instrumentGuesser(audio_file, bundle=None, plot=True):
    """Make an instrument timeline for any audio file using saved weights.
    Prints the intervals and saves a CSV and plot to results/timelines/."""

    if bundle is None or isinstance(bundle, str):
        bundle, reason = load_bundle(bundle or bundle_path("best"))
        if bundle is None:
            raise RuntimeError(f"Can't use saved weights: {reason}. "
                               "Train first: python neural_notes.py")

    import librosa

    audio, _ = librosa.load(audio_file, sr=SAMPLE_RATE, mono=True)
    vectors, starts = embed_waveform(audio, get_vggish(),
                                     bundle["hop_seconds"])
    window_scores = positive_proba(bundle["model"], vectors)
    intervals, smoothed = timeline_from_scores(bundle, window_scores, starts)

    print(f"\n{os.path.basename(audio_file)} "
          f"({len(audio) / SAMPLE_RATE:.1f} s, {bundle['name']}):")
    print_intervals(intervals)

    os.makedirs(TIMELINE_DIR, exist_ok=True)
    stem = safe_name(os.path.splitext(os.path.basename(audio_file))[0])
    tag = MODEL_TAGS.get(bundle["name"], "model")
    intervals.to_csv(os.path.join(TIMELINE_DIR,
                                  f"{stem}_{tag}_intervals.csv"),
                     index=False)
    save_window_scores(starts, smoothed, bundle,
                       os.path.join(TIMELINE_DIR, f"{stem}_{tag}_scores.csv"))
    if plot:
        plot_timeline(os.path.basename(audio_file), starts, smoothed,
                      intervals, bundle,
                      os.path.join(TIMELINE_DIR, f"{stem}_{tag}.png"))
    return intervals


def clip_timeline(bundle, frames, filename, annotated, out_dir):
    """Timeline for one clip from cached features (no VGGish needed)."""

    rows = frames[frames["filename"] == filename].sort_values("window")
    starts = rows["start_time"].to_numpy(dtype=float)
    scores = positive_proba(bundle["model"],
                            rows[FEATURE_COLUMNS].to_numpy(np.float32))
    intervals, smoothed = timeline_from_scores(bundle, scores, starts)

    stem = safe_name(os.path.splitext(os.path.basename(filename))[0])
    tag = MODEL_TAGS[bundle["name"]]
    os.makedirs(out_dir, exist_ok=True)
    intervals.to_csv(os.path.join(out_dir, f"{stem}_{tag}_intervals.csv"),
                     index=False)
    plot_timeline(os.path.basename(filename), starts, smoothed, intervals,
                  bundle, os.path.join(out_dir, f"{stem}_{tag}.png"),
                  annotated=annotated)
    return intervals


def demo_timelines(bundle, frames, clips):
    """Draw timelines for a few test clips with the most instruments.
    These clips have no timestamps, so it's a demo, not an evaluation."""

    test = clips[clips["split"] == "test"].copy()
    test["n_labels"] = test["labels"].str.count(";") + 1
    test["n_windows"] = test["filename"].map(
        frames.groupby("filename").size()
    )
    chosen = test.sort_values(["n_labels", "n_windows", "filename"],
                              ascending=[False, False, True]).head(DEMO_CLIPS)

    for clip in chosen.itertuples():
        annotated = set(clip.labels.split(";"))
        print(f"\n{os.path.basename(clip.filename)} (annotated: "
              f"{', '.join(INSTRUMENT_NAMES[c] for c in sorted(annotated))})")
        print_intervals(clip_timeline(bundle, frames, clip.filename,
                                      annotated, TIMELINE_DIR))


# ==========================================
# 10. EXPLAIN ONE CLIP
# ==========================================

def explain(query):
    """Show why each model predicted what it did for one clip: its scores
    vs thresholds, which split it was in, and timeline plots."""

    frames, clips = load_data(verbose=False)
    if frames is None:
        return

    names = clips["filename"]
    matches = names[names.map(os.path.basename)
                    .str.contains(query, case=False, regex=False)]
    if matches.empty:
        print(f'No clip name contains "{query}".')
        return
    if len(matches) > 1:
        print(f"{len(matches)} clips match; showing the first. Others:")
        for other in matches.iloc[1:11]:
            print("  ", os.path.basename(other))

    filename = matches.iloc[0]
    clip = clips[clips["filename"] == filename].iloc[0]
    annotated = set(clip["labels"].split(";"))

    print(f"\n{os.path.basename(filename)}")
    print(f"  annotated: "
          f"{', '.join(INSTRUMENT_NAMES[c] for c in sorted(annotated))}")
    print(f"  split: {clip['split']}")
    if clip["split"] == "train":
        print("  Note: the models trained on this clip, so these scores are "
              "more optimistic than on unseen audio.")
    elif clip["split"] == "val":
        print("  Note: thresholds were tuned on validation clips like this "
              "one.")

    rows = frames[frames["filename"] == filename].sort_values("window")
    X = rows[FEATURE_COLUMNS].to_numpy(np.float32)
    meta = rows[["filename", "labels"]]

    table = pd.DataFrame({
        "instrument": [INSTRUMENT_NAMES[c] for c in CLASSES],
        "annotated": ["yes" if c in annotated else "" for c in CLASSES],
    })
    verdicts = []

    for name in MODEL_TAGS:
        bundle, reason = load_bundle(bundle_path(name))
        if bundle is None:
            print(f"  {name}: can't load saved weights ({reason})")
            continue

        scores, _, _ = pool_clips(positive_proba(bundle["model"], X), meta,
                                  bundle["pooling"])
        predicted = scores_to_labels(scores, bundle["clip_thresholds"],
                                     force_top=True)[0]
        table[f"{name} score"] = np.round(scores[0], 2)
        table[f"{name} threshold"] = np.round(bundle["clip_thresholds"], 2)
        table[f"{name} predicted"] = ["yes" if p else "" for p in predicted]

        missed = [INSTRUMENT_NAMES[c] for c, p in zip(CLASSES, predicted)
                  if c in annotated and not p]
        extra = [INSTRUMENT_NAMES[c] for c, p in zip(CLASSES, predicted)
                 if c not in annotated and p]
        verdicts.append(f"  {name} ({bundle['pooling']} pooling): missed "
                        f"{', '.join(missed) or 'nothing'}; extra "
                        f"{', '.join(extra) or 'nothing'}")

        clip_timeline(bundle, frames, filename, annotated,
                      os.path.join(RESULTS_DIR, "explain"))

    print("\nClip scores vs thresholds:")
    print(table.to_string(index=False))
    print()
    print("\n".join(verdicts))
    print(f"\nTimeline plots saved to {os.path.join(RESULTS_DIR, 'explain')}/")


# ==========================================
# 11. MAIN
# ==========================================

def load_data(verbose=True):
    """Load (or extract) the features and assign the splits."""

    tables = [get_features("multi")]
    if USE_SINGLE_LABEL_DATA:
        tables.append(get_features("single"))

    if DEBUG_LIMIT:
        print("\nDEBUG extraction finished. Check the counts above, then set "
              "DEBUG_LIMIT = None for the full run.")
        return None, None

    frames = pd.concat(tables, ignore_index=True)
    clips = assign_splits(frames, verbose=verbose)
    return frames, clips


def main(weights_mode=None):

    weights_mode = weights_mode or WEIGHTS_MODE
    if weights_mode not in ("auto", "saved", "retrain"):
        raise ValueError(f"Unknown weights mode: {weights_mode}")

    print("Welcome to Neural Notes!")
    print(f"Weights mode: {weights_mode}")

    for folder in (FEATURE_DIR, MODEL_DIR, RESULTS_DIR, TIMELINE_DIR):
        os.makedirs(folder, exist_ok=True)

    # ---------- PHASE 1: FEATURES AND SPLITS ----------
    frames, clips = load_data()
    if frames is None:
        return

    test = split_arrays(frames, clips, "test")
    train = val = None

    # ---------- PHASE 2: GET WEIGHTS, THEN TEST ----------
    results, bundles = [], {}

    for name, (pipeline, grid) in build_models().items():

        bundle, source = None, "retrained"

        if weights_mode in ("auto", "saved"):
            bundle, reason = load_matching_bundle(name, clips)
            if bundle is not None:
                source = "saved"
                print(f"\nUsing saved {name} weights from {bundle_path(name)}")
            elif weights_mode == "saved":
                raise RuntimeError(
                    f"Can't use saved {name} weights: {reason}. "
                    "Run with --weights retrain (or auto)."
                )
            else:
                print(f"\nRetraining {name}: {reason}.")

        if bundle is None:
            if train is None:
                train = split_arrays(frames, clips, "train")
                val = split_arrays(frames, clips, "val")
            best = tune(name, pipeline, grid, train, val)
            bundle = make_bundle(best, clips)
            joblib.dump(bundle, bundle_path(name))
            print(f"Saved {name} weights to {bundle_path(name)}")

        bundles[name] = bundle
        metrics = evaluate(bundle, test)

        results.append({
            "Model": name,
            "Weights": source,
            "Best settings": describe_params(bundle["params"]),
            "Pooling": bundle["pooling"],
            "Thresholds": bundle["threshold_scheme"],
            "Val macro F1 (held-out)": round(bundle["val_macro_f1"], 4),
            "Test macro precision": round(metrics["precision"], 4),
            "Test macro recall": round(metrics["recall"], 4),
            "Test macro F1": round(metrics["macro_f1"], 4),
            "Test micro F1": round(metrics["micro_f1"], 4),
            "Avg instruments annotated": round(metrics["avg_annotated"], 2),
            "Avg instruments predicted": round(metrics["avg_predicted"], 2),
            "Test window macro F1": round(metrics["window_macro_f1"], 4),
        })

    table = pd.DataFrame(results)
    print("\n===== MODEL COMPARISON (identical splits) =====")
    print(table.to_string(index=False))
    table.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"),
                 index=False)

    thresholds = pd.DataFrame(
        {f"{name} {kind} threshold": np.round(bundle[f"{kind}_thresholds"], 2)
         for name, bundle in bundles.items() for kind in ("clip", "window")},
        index=[INSTRUMENT_NAMES[c] for c in CLASSES]
    )
    thresholds.to_csv(os.path.join(RESULTS_DIR, "thresholds.csv"),
                      index_label="instrument")

    # The default model is picked by validation score, not test
    best_name = max(bundles, key=lambda n: bundles[n]["val_macro_f1"])
    joblib.dump(bundles[best_name], bundle_path("best"))
    print(f"\nDefault instrumentGuesser: {best_name} "
          "(higher validation macro F1)")

    # ---------- PHASE 3: TIMELINE DEMOS ----------
    print("\n===== TIMELINE DEMOS (test clips, no timestamps) =====")
    for bundle in bundles.values():
        demo_timelines(bundle, frames, clips)
    print(f"\nTimelines saved to {TIMELINE_DIR}/")
    print("\nProject complete!")


def cli():
    weights = argparse.ArgumentParser(add_help=False)
    weights.add_argument(
        "--weights", choices=["auto", "saved", "retrain"],
        default=argparse.SUPPRESS,
        help="auto: reuse saved weights if they match the current settings "
             "and split, else retrain | saved: only use saved weights | "
             f"retrain: always retrain (default: {WEIGHTS_MODE})"
    )

    parser = argparse.ArgumentParser(description="Neural Notes",
                                     parents=[weights])
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("train", parents=[weights],
                        help="get weights, evaluate on test, draw demo "
                             "timelines (the default)")

    timeline = commands.add_parser("timeline",
                                   help="instrument timeline for an audio "
                                        "file")
    timeline.add_argument("audio", help="path to an audio file")
    timeline.add_argument("--model", choices=["best", "knn", "mlp"],
                          default="best")
    timeline.add_argument("--no-plot", action="store_true")

    explain_parser = commands.add_parser(
        "explain", help="why each model predicted what it did for one clip"
    )
    explain_parser.add_argument("clip", help="part of the clip's file name")

    args = parser.parse_args()

    if args.command == "timeline":
        instrumentGuesser(args.audio, bundle_path(args.model),
                          plot=not args.no_plot)
    elif args.command == "explain":
        explain(args.clip)
    else:
        main(getattr(args, "weights", None))

if __name__ == "__main__":
    cli()