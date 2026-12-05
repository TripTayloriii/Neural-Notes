"""
Neural Notes
============
Identify which instruments are playing in an audio recording, then estimate
when each one is active. Compares k-nearest neighbors (k-NN) and a multilayer
perceptron (MLP) on identical data splits.

Data: the multi-label portion of IRMAS (its testing set: 5-20 s excerpts, each
with a .txt listing the instruments present, from 11 categories).

1. Train the instrument classifier
   - VGGish turns audio into 128-d vectors, one per 0.96 s window, with a new
     window every 0.48 s (about 1 s windows overlapping by about 0.5 s).
   - Each window inherits its parent clip's labels as an 11-value 0/1 vector
     (an approximation: an instrument may be briefly silent in some windows).
   - Clips are split into train / validation / test with every excerpt of a
     source recording on the same side. Both models use the same split.
   - Hyperparameters and decision thresholds are chosen on validation only.
   - Test results per clip (window scores averaged over the clip): macro
     precision, macro recall, macro F1, plus a per-instrument report.

2. Generate an instrument timeline (instrumentGuesser)
   windows -> VGGish -> per-window probabilities -> median smoothing ->
   threshold -> merge consecutive detections, bridge short gaps, drop very
   short blips -> intervals such as "piano: 2.0-8.5 s".

Usage
-----
    python neural_notes.py                     # weights per WEIGHTS_MODE, then test
    python neural_notes.py --weights saved     # use saved weights, no training
    python neural_notes.py --weights retrain   # always retrain
    python neural_notes.py timeline song.wav   # timeline with the best model
    python neural_notes.py timeline song.wav --model knn
    python neural_notes.py explain "rufus wainwright - poses-14"

Weights modes
-------------
    auto    : reuse saved weights if they were made with the current settings
              and the same train/validation/test split; otherwise retrain
    saved   : only use saved weights (stops with the reason if they don't fit)
    retrain : always retrain and overwrite the saved weights

How predictions are made more balanced
--------------------------------------
    - Thresholds can be per instrument (common instruments need more
      evidence, rare ones less) or shared, decided on held-out data so the
      extra flexibility isn't rewarded unfairly. They are tuned on validation
      plus out-of-fold training clips, an instrument only gets its own
      threshold if it appears in enough different recordings.
    - IRMAS's single-label set is added to training, because rare
      instruments (cello, clarinet, flute, trumpet) appear in only a few songs
      among the multi-label clips.
    - The way window scores are combined into a clip score (mean / 75th
      percentile / max) is chosen on validation.
    - Optional oversampling of rare instruments is tried during tuning.
    - The MLP is tried with and without early stopping, which can stop
      multi-label training too early (under-confident, missed instruments).
    - The test report shows predicted vs annotated counts per instrument, and
      `explain` shows the scores behind one clip's prediction.

Setup
-----
    pip install torch librosa soundfile resampy scikit-learn pandas joblib matplotlib

The VGGish weights download automatically the first time (needs internet).
torch and librosa are only imported when audio has to be processed, so once
the feature CSVs exist, teammates can train without installing them.

Tip: set DEBUG_LIMIT = 50 first to check extraction on a few files. Debug runs
write to separate *_debug.csv files, so they never get mistaken for the full
feature set.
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

# Folder with the IRMAS testing set (the multi-label clips), searched
# recursively. Keep "Part1"/"Part2"/"Part3" in the folder names: the split
# below reads each clip's part from its folder path.
MULTI_LABEL_PATH = "IRMAS-TestingData"

# How to split clips into train / validation / test:
#   "parts"   : TEST_PARTS = final test set; TRAIN_VAL_PARTS are split into
#               train and validation by source recording
#   "grouped" : one random split of all clips by source recording
SPLIT_MODE = "parts"
TRAIN_VAL_PARTS = ["Part1", "Part2"]
TEST_PARTS = ["Part3"]
VAL_FRACTION = 0.2        # share of train/val recordings used for validation
TEST_FRACTION = 0.2       # only used when SPLIT_MODE = "grouped"

# Also train on IRMAS's single-label training set (6,705 clips of 3 s, label
# in the file name, e.g. '[cel][cla]0001__1.wav'). These clips only ever go
# into the training split; validation and test stay multi-label.
# On by default: in the multi-label clips, rare instruments (cello,
# clarinet, flute, trumpet) come from only a few songs, so a model trained on
# those alone learns the songs, not the instrument. The single-label set has
# hundreds of clips per instrument from many different recordings.
USE_SINGLE_LABEL_DATA = True
SINGLE_LABEL_PATH = "IRMAS-TrainingData"

# Windows
SAMPLE_RATE = 16000       # VGGish expects 16 kHz mono
WINDOW_SECONDS = 0.96     # fixed by VGGish
HOP_SECONDS = 0.48        # must divide 0.96 evenly: 0.96, 0.48, 0.32, 0.24
FEATURE_COUNT = 128
FEATURE_COLUMNS = [f"feature_{i+1}" for i in range(FEATURE_COUNT)]

# Timeline settings (shared by validation, test and instrumentGuesser)
SMOOTH_WINDOWS = 5           # median filter length (5 x 0.48 s = about 2.4 s)
MAX_GAP_SECONDS = 1.0        # bridge gaps up to this long
MIN_DURATION_SECONDS = 1.0   # drop detections shorter than this
DEMO_CLIPS = 3               # test clips to draw timelines for after training

# Saved weights: "auto", "saved" or "retrain" (see the top of this file).
# The --weights command-line option overrides this.
WEIGHTS_MODE = "auto"

# Tuning choices (model settings and pooling picked on validation)
POOLING_OPTIONS = ["mean", "p75", "max"]   # window scores -> clip score
THRESHOLD_SCHEMES = ["shared", "per-instrument"]   # chosen by held-out F1

# Thresholds are tuned on validation clips PLUS out-of-fold predictions for
# the multi-label training clips (each scored by a model that never saw its
# song). That gives several times more examples of rare instruments than
# validation alone, so their thresholds stop landing at extremes.
OUT_OF_FOLD_THRESHOLDS = True
THRESHOLD_FOLDS = 3

# An instrument only gets its own threshold if it appears in at least this
# many DIFFERENT recordings in the tuning clips (excerpts of one song are
# near-duplicates, so they don't count separately). Otherwise it gets the
# median of the other instruments' thresholds.
MIN_THRESHOLD_RECORDINGS = 8

# Thresholds considered. Finer steps at the low end: models trained with the
# single-label clips (one instrument each) give secondary instruments in a
# mixture fairly low scores, so useful thresholds can sit well below 0.1.
# Low values are only risky when fitted to one or two songs, which
# MIN_THRESHOLD_RECORDINGS now prevents.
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
    """Each clip.wav has a clip.txt listing every instrument present."""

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
    """
    Single-label files carry their label as the FIRST bracketed tag, e.g.
    '[cla][jaz_blu]0123__2.wav' -> 'cla'. Later tags are drums/genre, and the
    genre tag [cla] (classical) would otherwise be mistaken for clarinet.
    """

    match = re.search(r"\[([a-z]{3})\]", os.path.basename(path))
    return match.group(1) if match else None


def load_single_label_files():
    """IRMAS training set; label from the file name, folder layout ignored."""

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
    """'Part1' / 'Part2' / 'Part3' from the clip's folder names."""

    match = re.search(r"part\s*(\d+)", os.path.dirname(path), flags=re.I)
    return f"Part{match.group(1)}" if match else "unknown"


def recording_key(path, source):
    """
    Source recording of a clip, so all of its excerpts stay together.
      multi-label : '(02) dont kill the whale-4.wav' -> '(02) dont kill the whale'
      single-label: '[cel][cla]0001__2.wav'          -> '[cel][cla]0001'
    """

    stem = os.path.splitext(os.path.basename(path))[0]
    if source == "multi":
        return "song:" + re.sub(r"-\d+$", "", stem).strip()
    return "rec:" + re.sub(r"__\d+$", "", stem)


# ==========================================
# 2. VGGISH
# ==========================================

_vggish_model = None


def load_vggish_model():
    """Pretrained VGGish (PyTorch port, weights identical to Google's)."""

    import torch

    model = torch.hub.load("harritaylor/torchvggish", "vggish")
    model.eval()
    return model


def get_vggish():
    """Load VGGish once, only when audio actually needs processing."""

    global _vggish_model
    if _vggish_model is None:
        _vggish_model = load_vggish_model()
    return _vggish_model


def embed_waveform(audio, model, hop_seconds=HOP_SECONDS):
    """
    VGGish natively gives back-to-back 0.96 s windows. For a smaller hop, run
    it again on the audio shifted by hop, 2*hop, ... and interleave, which
    gives 0.96 s windows starting every `hop_seconds`.

    Returns (vectors of shape (n_windows, 128), start_times in seconds).
    """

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

        # torchvggish squeezes its output, so one window comes back as (128,)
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
    """Audio file -> (vectors (n_windows, 128), window start times)."""

    import librosa

    audio, _ = librosa.load(audio_file, sr=SAMPLE_RATE, mono=True)
    return embed_waveform(audio, model)


# ==========================================
# 3. EXTRACT AND CACHE WINDOW FEATURES
# ==========================================

def extract_features(files, labels, output_path, model):
    """One row per clip per window. Never leaves an empty or partial CSV."""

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

    # Write to a temp file first so a crash mid-write can't leave a
    # half-finished CSV that later runs would treat as valid.
    temp_path = output_path + ".tmp"
    df.to_csv(temp_path, index=False, float_format="%.6g")
    os.replace(temp_path, output_path)

    print(f"Saved {len(df)} windows from {df['filename'].nunique()} clips "
          f"to {output_path}")
    return df


def get_features(source):
    """
    Load cached window features for 'multi' or 'single' clips, or extract
    them. The hop is part of the file name, so changing HOP_SECONDS never
    reuses features made with a different hop.
    """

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
    """'pia;voi' strings -> 0/1 matrix with one column per instrument."""

    binarizer = MultiLabelBinarizer(classes=CLASSES)
    return binarizer.fit_transform(pd.Series(label_strings).str.split(";"))


def grouped_split(index, groups, fraction):
    """Split `index` so ~fraction of the recordings land in the first part."""

    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction,
                                 random_state=RANDOM_STATE)
    rest, chosen = next(splitter.split(np.zeros(len(index)), groups=groups))
    return index[chosen], index[rest]


def assign_splits(frames, verbose=True):
    """One row per clip with its 'split': train / val / test."""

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
    """Print clip / recording / window counts and instrument coverage."""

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

    # Clips AND distinct recordings per instrument. Recordings matter more:
    # 30 clarinet clips cut from 2 songs teach the model those 2 songs.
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
    """(X, Y, meta) for one split; rows sorted by clip, then time."""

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
    """
    Each model is a Pipeline, so the scaler is fit on training data only and
    gets saved together with the model. Both models get an 11-column 0/1
    label matrix, so every instrument gets its own independent probability
    (two instruments can both score high in the same window).

    "balance" is not a model setting: it decides whether training windows
    of rare instruments are repeated (see oversample_rare). It is tuned on
    validation like the rest.
    """

    knn = Pipeline([
        ("scale", StandardScaler()),
        ("model", KNeighborsClassifier()),
    ])
    knn_grid = {
        "model__n_neighbors": [5, 15, 25, 45],
        "model__weights": ["uniform", "distance"],
        "balance": [False, True],
    }

    # Early stopping is tried both ways. For multi-label targets,
    # MLPClassifier's early stopping judges progress by exact-match accuracy
    # (all 11 labels right at once), a noisy signal that can stop training
    # too early and leave the network under-confident (missed instruments).
    # Without it, training runs max_iter epochs and alpha limits overfitting.
    # Validation decides which works better on your data.
    mlp = Pipeline([
        ("scale", StandardScaler()),
        ("model", MLPClassifier(
            activation="relu",
            max_iter=150,
            random_state=RANDOM_STATE,
        )),
    ])
    mlp_grid = {
        # One hidden-layer size keeps tuning time reasonable now that the
        # single-label clips roughly double the training set; add (128,)
        # back if you have time to spare.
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
    """
    Repeat training windows that contain rare instruments, so common ones
    (e.g. acoustic guitar, voice) don't drown them out. A window is repeated
    sqrt(most common count / count of its rarest instrument) times, rounded.
    The square root keeps the rarest classes from being copied too often.
    """

    counts = Y.sum(axis=0).astype(float)
    factor = np.sqrt(counts.max() / np.where(counts > 0, counts, np.inf))
    row_factor = (Y * factor).max(axis=1)
    repeats = np.clip(np.rint(row_factor), 1, None).astype(int)
    index = np.repeat(np.arange(len(X)), repeats)
    return X[index], Y[index]


def positive_proba(model, X):
    """
    Probability that each instrument is present: shape (n_rows, 11).
    MLPClassifier already returns this. k-NN returns one (n_rows, 2) array per
    instrument, so take the 'present' column of each.
    """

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
    """
    Index of the middle of the best-scoring candidates. Ties are common (when
    scores separate cleanly, many thresholds give the same F1); taking the
    first would always pick the lowest, most trigger-happy threshold.
    """

    values = np.asarray(values, dtype=float)
    best = np.flatnonzero(values >= values.max() - 1e-9)
    return best[len(best) // 2]


def recordings_per_instrument(truth, groups):
    """How many different recordings contain each instrument."""

    groups = np.asarray(groups)
    return np.array([len(set(groups[truth[:, j] == 1]))
                     for j in range(truth.shape[1])])


def pool_clips(window_scores, meta, how):
    """
    One score per instrument per clip from its window scores.
    'mean' = average window, 'max' = best window, 'p75' = 75th percentile.
    Mean dilutes an instrument that only plays part of the clip; max is
    easily fooled by one bad window; percentiles sit in between.
    """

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
    """
    'present' where score >= that instrument's threshold. With force_top,
    the instrument furthest above (or least below) its own threshold is
    always included, since every IRMAS clip has at least one. Not used for
    single windows, which may genuinely contain none.
    """

    thresholds = np.broadcast_to(np.asarray(thresholds, dtype=float),
                                 (scores.shape[1],))
    predicted = (scores >= thresholds).astype(int)
    if force_top:
        top = (scores / thresholds).argmax(axis=1)
        predicted[np.arange(len(scores)), top] = 1
    return predicted


def f1_per_instrument(truth, predicted):
    """F1 for each column of 0/1 matrices (fast, no sklearn overhead)."""

    truth, predicted = truth.astype(bool), predicted.astype(bool)
    tp = (truth & predicted).sum(axis=0)
    fp = (~truth & predicted).sum(axis=0)
    fn = (truth & ~predicted).sum(axis=0)
    denominator = 2 * tp + fp + fn
    return np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 0.0)


def fit_thresholds(scheme, scores, truth, groups, force_top):
    """
    'shared': one threshold for every instrument (best macro F1).

    'per-instrument': each instrument gets the threshold that maximises its
    own F1. A shared threshold can suit no one: frequent instruments
    (acoustic guitar, voice, piano) score high almost everywhere and need a
    high bar, while rare ones need a low bar or are never detected.

    An instrument found in fewer than MIN_THRESHOLD_RECORDINGS different
    recordings can't be tuned reliably (a threshold fitted to one or two
    songs is what produced 0.05 for clarinet), so it gets the median of the
    other instruments' thresholds instead.
    """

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
    """
    Choose the threshold scheme honestly, then fit it on all tuning clips.

    Per-instrument thresholds fit the tuning data better almost by
    definition (11 knobs instead of 1), so comparing them on the same data
    they were tuned on would always favour them. Instead, the clips are
    split into two halves by recording: thresholds are tuned on one half and
    scored on the other, then the other way round. The scheme with the
    higher held-out macro F1 wins.

    Returns (scheme, thresholds, held-out macro F1).
    """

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
    """
    Median filter over time for each instrument. Removes detections (or
    gaps) shorter than about half the filter length.
    """

    if size <= 1 or len(scores) < 2:
        return scores

    from scipy.ndimage import median_filter
    return median_filter(scores, size=(size, 1), mode="nearest")


def smooth_by_clip(window_scores, meta, size):
    """Smooth each clip separately (rows must be sorted by clip and time)."""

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
    """
    Fit every setting on train. For each, try every pooling option and
    threshold scheme, scored by held-out macro F1 on validation clips (see
    pick_thresholds). Keep the best combination, then pick the window
    thresholds for timelines the same way on smoothed validation windows.
    """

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

    # ---- Final thresholds, on as many multi-label clips as possible ----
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
    """
    Scores for the rows marked `needed`, each from a model trained without
    that row's recording (GroupKFold by recording).
    """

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
    """Final scores on the held-out test clips."""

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

    # Window level, after smoothing (approximate: windows are scored against
    # their parent clip's labels)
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
    """
    Every setting that changes what a model learns or how it is tuned.
    Saved weights are only reused when this matches exactly.
    MAX_GAP_SECONDS and MIN_DURATION_SECONDS are left out on purpose: they
    only post-process timelines, so you can change them without retraining.
    """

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
    """clip file name -> split, compared by file name so moving the IRMAS
    folder doesn't count as a different split."""

    return dict(zip(clips["filename"].map(os.path.basename), clips["split"]))


def make_bundle(best, clips):
    """Everything needed to evaluate or make timelines later, in one file."""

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
    """Load a saved instrumentGuesser, or explain why it can't be used."""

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
    """Saved weights for `name`, only if made with these settings/splits."""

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
    """
    The stretch of time each window stands for: centre +/- hop/2, so
    neighbouring windows tile the timeline without overlapping. The first
    window starts at its own start and the last ends at its own end.
    """

    centers = starts + bundle["window_seconds"] / 2
    lo = centers - bundle["hop_seconds"] / 2
    hi = centers + bundle["hop_seconds"] / 2
    lo[0] = starts[0]
    hi[-1] = starts[-1] + bundle["window_seconds"]
    return lo, hi


def merge_detections(lo, hi, active, max_gap, min_duration):
    """Merge consecutive active windows, bridge short gaps, drop blips."""

    intervals = []
    for i in np.flatnonzero(active):
        if intervals and lo[i] - intervals[-1][1] <= max_gap + 1e-9:
            intervals[-1][1] = max(intervals[-1][1], hi[i])
        else:
            intervals.append([lo[i], hi[i]])
    return [(a, b) for a, b in intervals if b - a >= min_duration - 1e-9]


def timeline_from_scores(bundle, window_scores, starts):
    """Per-window probabilities -> smoothed scores + instrument intervals."""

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
    """
    Two panels on one time axis: smoothed probability per instrument
    (one-hue sequential scale) and the detected intervals, with each
    instrument's threshold printed at the right.
    """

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
    """File-name-safe version of a clip or model name."""

    return re.sub(r"[^A-Za-z0-9 ._-]+", "", text).strip() or "audio"


def save_window_scores(starts, smoothed, bundle, path):
    table = pd.DataFrame({"start_time": starts,
                          "end_time": starts + bundle["window_seconds"]})
    for j, code in enumerate(bundle["classes"]):
        table[INSTRUMENT_NAMES[code]] = np.round(smoothed[:, j], 4)
    table.to_csv(path, index=False)


def instrumentGuesser(audio_file, bundle=None, plot=True):
    """
    Estimate when each instrument is active in any audio file.
    Returns a DataFrame of intervals (instrument, start, end in seconds) and
    saves it, the smoothed window scores and a plot to results/timelines/.
    """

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
    """Timeline for one cached clip (no VGGish needed)."""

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
    """
    Timelines for a few test clips. Picks clips with the most annotated
    instruments, then the longest. These clips have no timestamps, so this
    is a demonstration, not a timing evaluation.
    """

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
    """
    Show why each saved model predicted what it did for one IRMAS clip:
    its annotation, every instrument's clip score next to that model's
    threshold, and which split the clip was in. Also draws both timelines.
    """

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
    """Cached features (extracted if needed) + clip splits."""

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

    # The default instrumentGuesser is chosen on VALIDATION, not test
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
