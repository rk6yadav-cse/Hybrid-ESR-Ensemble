# hybrid ser enseble with multiple SOTA models, pooling ablation, and full experiment logging for RAVDESS Speech Emotion Recognition
# RAVDESS Speech SER pipeline with full experiment logging
# -----------------------------------------------------------------
# Saves, for every run where applicable:
# classification_report.txt
# confusion_matrix.png
# dataset_manifest.json
# history.pkl
# label_encoder.pkl
# loss_accuracy.png
# metrics_summary.json
# model_best.keras
# model_last.keras
# model_summary.txt
# scaler.pkl
# training_history.csv
# roc_curve.png
# roc_auc.json
# epoch_timing.json
# epoch_timing.csv
# trainable_params.json
# cross_validation.json (optional)
# ablation_summary.json (optional)
# comparison_summary.json / .csv / .png (global)
#
# Best-performing setup based on your logs:
#   model: microsoft/wavlm-large
#   pooling: mean_std
#   augmentation: False
#   classifier: strong MLP
#   optional ensemble: wavlm-large + hubert-large

import os
import csv
import json
import time
import pickle
import random
from datetime import datetime
from collections import Counter
from typing import Dict, List, Tuple, Optional

import librosa
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, CSVLogger, ModelCheckpoint

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
    roc_curve,
    auc,
)

try:
    import torch
    from transformers import AutoModel, AutoFeatureExtractor, AutoProcessor, Wav2Vec2FeatureExtractor, WhisperProcessor
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False


# ========================= CONFIG =========================
DATASET_PATH = r"./../RAVDESS"
MODEL_SAVE_ROOT = r"./../results"
EMBEDDINGS_DIR = r"embeddings_cache"
SUMMARY_DIR = os.path.join(MODEL_SAVE_ROOT, "summary")

AUDIO_SR = 16000
RANDOM_STATE = 42
VAL_SIZE = 0.20
BATCH_SIZE = 32
EMBED_BATCH_SIZE = 4

# Best configuration from your measured runs
POOLING_MODE = "mean_std"      # "mean", "mean_std", "attention"
USE_AUDIO_AUGMENTATION = False  # augmentation lowered your accuracy
USE_CLASS_WEIGHT = False        # keep off; your classes are already close enough

# Classifier
CLASSIFIER_LR = 3e-4
CLASSIFIER_DROPOUT = 0.35
CLASSIFIER_L2 = 1e-4
LABEL_SMOOTHING = 0.02

# Comment/uncomment to run one or two models at a time
MODELS_TO_RUN = [
    "microsoft/wavlm-large",
    "facebook/hubert-large-ls960-ft",
    # "microsoft/wavlm-base",
    # "jonatasgrosman/wav2vec2-large-xlsr-53-english",
    # "facebook/wav2vec2-large-960h",
    # "facebook/wav2vec2-base-960h",
]

# Epoch comparison list
EPOCHS_TO_RUN = [
    130,
    100,
    150,
]

# Optional research extras
RUN_ABLATION_STUDY = True        # pooling ablation per model
RUN_CROSS_VALIDATION = True      # 3-fold CV per model (can take time)
CV_SPLITS = 3
ENSEMBLE_ENABLED = True
ENSEMBLE_NAME = "ser_hybrid_ensemble"
ENSEMBLE_METHOD = "mean_prob"   # "mean_prob" only for now

# Save artifacts
SAVE_PLOTS = True
SAVE_HISTORY = True

os.makedirs(MODEL_SAVE_ROOT, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
os.makedirs(SUMMARY_DIR, exist_ok=True)

HF_TOKEN = os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HF_TOKEN") or None

emotion_map = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}


# ========================= REPRODUCIBILITY =========================
def set_global_seed(seed: int = RANDOM_STATE):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    if TRANSFORMERS_AVAILABLE:
        try:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass


set_global_seed(RANDOM_STATE)


# ========================= UTILITIES =========================
def make_run_dir(prefix: str = "run", epochs: Optional[int] = None) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = prefix if epochs is None else f"{prefix}_epochs_{epochs}"
    run_dir = os.path.join(MODEL_SAVE_ROOT, f"{name}_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def clear_keras():
    try:
        tf.keras.backend.clear_session()
    except Exception:
        pass


def now_perf():
    return time.perf_counter()


# ========================= DATASET =========================
def scan_dataset(dataset_path: str = DATASET_PATH, debug: bool = False) -> Tuple[List[str], List[str]]:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    files, labels = [], []
    for root, _, fnames in os.walk(dataset_path):
        for fname in fnames:
            if not fname.lower().endswith(".wav"):
                continue
            parts = fname.split("-")
            if len(parts) >= 3 and parts[2] in emotion_map:
                files.append(os.path.join(root, fname))
                labels.append(emotion_map[parts[2]])

    if not files:
        raise ValueError("No wav files found in dataset.")

    pairs = sorted(zip(files, labels), key=lambda x: x[0])
    files, labels = zip(*pairs)
    files, labels = list(files), list(labels)

    if debug:
        print(f"Found {len(files)} audio files across {len(set(labels))} labels.")
        print("Class counts:", dict(Counter(labels)))

    return files, labels


# ========================= POOLING =========================
def pool_hidden_states(hidden_states, mode: str = POOLING_MODE):
    if mode == "mean":
        return hidden_states.mean(dim=1)
    if mode == "mean_std":
        return torch.cat([hidden_states.mean(dim=1), hidden_states.std(dim=1)], dim=-1)
    logits = hidden_states.mean(dim=2)
    weights = torch.softmax(logits, dim=1).unsqueeze(-1)
    return torch.sum(hidden_states * weights, dim=1)


# ========================= EMBEDDING BACKEND =========================
def load_embedding_backend(model_name: str, cache_dir: Optional[str] = None, device: Optional[str] = None):
    if not TRANSFORMERS_AVAILABLE:
        raise RuntimeError("transformers/torch are not available.")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kwargs = {}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if HF_TOKEN:
        kwargs["token"] = HF_TOKEN

    processor = None

    if "whisper" in model_name.lower():
        try:
            processor = WhisperProcessor.from_pretrained(model_name, **kwargs)
        except Exception:
            processor = None

    if processor is None:
        try:
            processor = AutoFeatureExtractor.from_pretrained(model_name, **kwargs)
        except Exception:
            try:
                processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name, **kwargs)
            except Exception:
                processor = AutoProcessor.from_pretrained(model_name, **kwargs)

    model = AutoModel.from_pretrained(model_name, **kwargs).to(device)
    model.eval()

    return {"device": device, "processor": processor, "model": model}


# ========================= EMBEDDING EXTRACTION =========================
def extract_embeddings_batch(
    files: List[str],
    backend: Dict,
    sr: int = AUDIO_SR,
    batch_size: int = EMBED_BATCH_SIZE,
    pooling_mode: str = POOLING_MODE,
) -> np.ndarray:
    device = backend["device"]
    processor = backend["processor"]
    model = backend["model"]

    all_embeddings = []
    for start in range(0, len(files), batch_size):
        batch_files = files[start:start + batch_size]
        batch_wavs = []
        for f in batch_files:
            wav, _ = librosa.load(f, sr=sr)
            batch_wavs.append(np.asarray(wav, dtype=np.float32))

        inputs = processor(batch_wavs, sampling_rate=sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = model(**inputs, output_hidden_states=False, return_dict=True)
            hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
            pooled = pool_hidden_states(hidden, mode=pooling_mode)
            all_embeddings.append(pooled.detach().cpu().numpy())

        if (start // batch_size + 1) % 10 == 0:
            print(f"...embedded {min(start + batch_size, len(files))}/{len(files)}")

    return np.vstack(all_embeddings).astype(np.float32)


def cache_path_for(model_name: str, pooling_mode: str) -> str:
    safe_model = model_name.replace("/", "_")
    return os.path.join(EMBEDDINGS_DIR, f"emb_{safe_model}_{pooling_mode}_sr{AUDIO_SR}.npy")


def build_or_load_embeddings(model_name: str, files: List[str], pooling_mode: str = POOLING_MODE) -> np.ndarray:
    cache_file = cache_path_for(model_name, pooling_mode)
    if os.path.exists(cache_file):
        print("Loading cached embeddings:", cache_file)
        return np.load(cache_file)

    print("Loading embedding backend...")
    backend = load_embedding_backend(model_name)
    X = extract_embeddings_batch(files, backend, sr=AUDIO_SR, batch_size=EMBED_BATCH_SIZE, pooling_mode=pooling_mode)
    np.save(cache_file, X)
    print("Saved embeddings to", cache_file)

    try:
        del backend["model"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return X


def embed_single_wav(wav_path: str, model_name: str, pooling_mode: str = POOLING_MODE) -> np.ndarray:
    backend = load_embedding_backend(model_name)
    wav, _ = librosa.load(wav_path, sr=AUDIO_SR)
    wav = np.asarray(wav, dtype=np.float32)
    device = backend["device"]
    processor = backend["processor"]
    model = backend["model"]

    inputs = processor(wav, sampling_rate=AUDIO_SR, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=False, return_dict=True)
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        pooled = pool_hidden_states(hidden, mode=pooling_mode)
        emb = pooled.detach().cpu().numpy().astype(np.float32)

    try:
        del backend["model"]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return emb


# ========================= CLASSIFIER =========================
def build_classifier(input_dim: int, n_classes: int, lr: float = CLASSIFIER_LR, dropout: float = CLASSIFIER_DROPOUT, l2: float = CLASSIFIER_L2):
    reg = tf.keras.regularizers.l2(l2)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(1024, kernel_regularizer=reg),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(512, kernel_regularizer=reg),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(256, kernel_regularizer=reg),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(128, kernel_regularizer=reg),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    return model


# ========================= CALLBACKS / LOGGING =========================
class EpochTimingCallback(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.epoch_times = []
        self._start = None

    def on_epoch_begin(self, epoch, logs=None):
        self._start = now_perf()

    def on_epoch_end(self, epoch, logs=None):
        if self._start is not None:
            self.epoch_times.append(now_perf() - self._start)


def save_trainable_params(model: tf.keras.Model, run_dir: str):
    total = int(model.count_params())
    trainable = int(np.sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]))
    non_trainable = int(np.sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights]))
    data = {
        "total_params": total,
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
    }
    save_json(data, os.path.join(run_dir, "trainable_params.json"))
    with open(os.path.join(run_dir, "model_summary.txt"), "a", encoding="utf-8") as f:
        f.write("\n" + json.dumps(data, indent=2) + "\n")
    return data


# ========================= METRIC ARTIFACTS =========================
def plot_loss_accuracy(history, out_dir):
    if not SAVE_PLOTS:
        return
    hist = history.history if hasattr(history, "history") else history
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(hist.get("loss", []), label="train_loss")
    plt.plot(hist.get("val_loss", []), label="val_loss")
    plt.legend()
    plt.title("Loss")

    plt.subplot(1, 2, 2)
    plt.plot(hist.get("accuracy", []), label="train_acc")
    plt.plot(hist.get("val_accuracy", []), label="val_acc")
    plt.legend()
    plt.title("Accuracy")

    plt.tight_layout()
    out = os.path.join(out_dir, "loss_accuracy.png")
    plt.savefig(out)
    plt.close()
    print("Saved", out)


def save_classification_artifacts(y_true, y_pred, class_names, run_dir):
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    with open(os.path.join(run_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "confusion_matrix.png"))
    plt.close()
    print("Saved classification report and confusion matrix.")


def save_roc_artifacts(y_true, probs, class_names, run_dir):
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fpr = {}
    tpr = {}
    roc_auc = {}

    # micro-average
    fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), probs.ravel())
    roc_auc["micro"] = float(auc(fpr["micro"], tpr["micro"]))

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], probs[:, i])
        roc_auc[class_names[i]] = float(auc(fpr[i], tpr[i]))

    macro_auc = float(np.mean([roc_auc[c] for c in class_names]))
    roc_auc["macro"] = macro_auc

    plt.figure(figsize=(10, 8))
    plt.plot(fpr["micro"], tpr["micro"], label=f"micro-average (AUC = {roc_auc['micro']:.4f})")
    for i, cname in enumerate(class_names):
        plt.plot(fpr[i], tpr[i], lw=1, label=f"{cname} (AUC = {roc_auc[cname]:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "roc_curve.png"))
    plt.close()

    save_json(roc_auc, os.path.join(run_dir, "roc_auc.json"))
    return roc_auc


def save_epoch_timing(epoch_times: List[float], run_dir: str):
    data = {
        "epoch_times_seconds": [float(x) for x in epoch_times],
        "avg_epoch_time_seconds": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "total_train_time_seconds": float(np.sum(epoch_times)) if epoch_times else 0.0,
    }
    save_json(data, os.path.join(run_dir, "epoch_timing.json"))
    with open(os.path.join(run_dir, "epoch_timing.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "seconds"])
        for i, sec in enumerate(epoch_times, start=1):
            writer.writerow([i, f"{sec:.6f}"])
    return data


# ========================= SPLITS / CV / ABLATION =========================
def make_split(labels: List[str]):
    idx = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=VAL_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    return np.array(train_idx), np.array(test_idx)


def run_cross_validation(model_name: str, files: List[str], labels: List[str], pooling_mode: str = POOLING_MODE, n_splits: int = CV_SPLITS):
    """Cross-validation on cached embeddings. Saves cross_validation.json and a small summary plot."""
    if n_splits < 2:
        return None

    y_all = LabelEncoder().fit_transform(labels)
    X = build_or_load_embeddings(model_name, files, pooling_mode=pooling_mode)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    fold_results = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y_all), start=1):
        clear_keras()
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_va = scaler.transform(X[va_idx])
        y_tr = to_categorical(y_all[tr_idx])
        y_va = y_all[va_idx]

        model = build_classifier(X_tr.shape[1], y_tr.shape[1])
        early = EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True, mode="max", verbose=0)
        reduce_lr = ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, min_lr=1e-6, verbose=0)

        model.fit(
            X_tr,
            y_tr,
            validation_data=(X_va, to_categorical(y_va)),
            epochs=60,
            batch_size=BATCH_SIZE,
            verbose=0,
            callbacks=[early, reduce_lr],
        )

        probs = model.predict(X_va, verbose=0)
        pred = np.argmax(probs, axis=1)
        fold_results.append({
            "fold": fold,
            "accuracy": float(accuracy_score(y_va, pred)),
            "macro_f1": float(f1_score(y_va, pred, average="macro")),
            "weighted_f1": float(f1_score(y_va, pred, average="weighted")),
        })

    cv_summary = {
        "model_name": model_name,
        "pooling_mode": pooling_mode,
        "n_splits": n_splits,
        "fold_results": fold_results,
        "mean_accuracy": float(np.mean([r["accuracy"] for r in fold_results])),
        "std_accuracy": float(np.std([r["accuracy"] for r in fold_results])),
        "mean_macro_f1": float(np.mean([r["macro_f1"] for r in fold_results])),
    }

    return cv_summary


def run_ablation_study(model_name: str, files: List[str], labels: List[str], train_idx: np.ndarray, test_idx: np.ndarray):
    """Pooling ablation study for one model. Saves ablation_summary.json and a bar plot."""
    y_all = LabelEncoder().fit_transform(labels)
    results = []
    for pooling in ["mean", "mean_std", "attention"]:
        clear_keras()
        X = build_or_load_embeddings(model_name, files, pooling_mode=pooling)
        X_train = StandardScaler().fit_transform(X[train_idx])
        X_test = StandardScaler().fit(X[train_idx]).transform(X[test_idx])
        y_train_enc = y_all[train_idx]
        y_test_enc = y_all[test_idx]
        y_train = to_categorical(y_train_enc)
        y_test = to_categorical(y_test_enc)
        model = build_classifier(X_train.shape[1], y_train.shape[1])
        early = EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True, mode="max", verbose=0)
        model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=40, batch_size=BATCH_SIZE, verbose=0, callbacks=[early])
        probs = model.predict(X_test, verbose=0)
        pred = np.argmax(probs, axis=1)
        results.append({
            "pooling_mode": pooling,
            "accuracy": float(accuracy_score(y_test_enc, pred)),
            "macro_f1": float(f1_score(y_test_enc, pred, average="macro")),
        })

    return results


# ========================= TRAINING =========================
def train_for_model(
    model_name: str,
    epochs: int,
    files: List[str],
    labels: List[str],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    pooling_mode: str = POOLING_MODE,
):
    clear_keras()
    safe_model_name = model_name.replace("/", "_")
    run_dir = make_run_dir(prefix=f"ser_{safe_model_name}", epochs=epochs)
    print("Run directory:", run_dir)

    save_json(
        {
            "model_name": model_name,
            "pooling_mode": pooling_mode,
            "epochs": epochs,
            "files_count": len(files),
            "class_counts": dict(Counter(labels)),
            "random_state": RANDOM_STATE,
            "use_audio_augmentation": USE_AUDIO_AUGMENTATION,
            "use_class_weight": USE_CLASS_WEIGHT,
            "ensemble_enabled": ENSEMBLE_ENABLED,
        },
        os.path.join(run_dir, "dataset_manifest.json"),
    )

    le = LabelEncoder()
    y_all = le.fit_transform(labels)
    save_pickle(le, os.path.join(run_dir, "label_encoder.pkl"))

    X = build_or_load_embeddings(model_name, files, pooling_mode=pooling_mode)

    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train_enc = y_all[train_idx]
    y_test_enc = y_all[test_idx]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    save_pickle(scaler, os.path.join(run_dir, "scaler.pkl"))

    y_train = to_categorical(y_train_enc)
    y_test = to_categorical(y_test_enc)

    set_global_seed(RANDOM_STATE)
    model = build_classifier(X_train.shape[1], y_train.shape[1])
    with open(os.path.join(run_dir, "model_summary.txt"), "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda s: f.write(s + "\n"))

    params = save_trainable_params(model, run_dir)

    class_weights = None
    if USE_CLASS_WEIGHT:
        classes = np.unique(y_train_enc)
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train_enc)
        class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
        print("Using class weights:", class_weights)

    checkpoint = ModelCheckpoint(
        os.path.join(run_dir, "model_best.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        save_weights_only=False,
        mode="max",
        verbose=1,
    )
    csvlog = CSVLogger(os.path.join(run_dir, "training_history.csv"))
    early = EarlyStopping(monitor="val_accuracy", patience=12, restore_best_weights=True, mode="max", verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", patience=4, factor=0.5, min_lr=1e-6, verbose=1)
    epoch_timer = EpochTimingCallback()

    train_start = now_perf()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, csvlog, early, reduce_lr, epoch_timer],
        class_weight=class_weights,
        verbose=1,
    )
    train_total_time = float(now_perf() - train_start)

    model.save(os.path.join(run_dir, "model_last.keras"))
    if SAVE_HISTORY:
        save_pickle(history.history, os.path.join(run_dir, "history.pkl"))
    plot_loss_accuracy(history, run_dir)

    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    y_true = y_test_enc
    class_names = list(le.classes_)

    save_classification_artifacts(y_true, y_pred, class_names, run_dir)
    roc_auc = save_roc_artifacts(y_true, probs, class_names, run_dir)
    timing = save_epoch_timing(epoch_timer.epoch_times, run_dir)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "roc_auc_macro": float(roc_auc["macro"]),
        "roc_auc_micro": float(roc_auc["micro"]),
        "train_time_seconds": train_total_time,
        "avg_epoch_time_seconds": timing["avg_epoch_time_seconds"],
        "total_epoch_time_seconds": timing["total_train_time_seconds"],
        "model_name": model_name,
        "epochs": epochs,
        "pooling_mode": pooling_mode,
        "trainable_params": params["trainable_params"],
        "non_trainable_params": params["non_trainable_params"],
        "total_params": params["total_params"],
    }
    save_json(metrics, os.path.join(run_dir, "metrics_summary.json"))
    print("Training complete. Artifacts in:", run_dir)
    print(metrics)

    return {
        "run_dir": run_dir,
        "model_name": model_name,
        "epochs": epochs,
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
        "label_encoder": le,
        "scaler": scaler,
        "class_names": class_names,
        "model_path": os.path.join(run_dir, "model_best.keras"),
        "trainable_params": params["trainable_params"],
        "non_trainable_params": params["non_trainable_params"],
        "total_params": params["total_params"],
    }


# ========================= ENSEMBLE / COMPARISON =========================
def evaluate_ensemble(model_runs: List[Dict], ensemble_run_dir: str):
    if len(model_runs) < 2:
        return None

    y_true = model_runs[0]["y_true"]
    class_names = model_runs[0]["class_names"]
    probs_list = [mr["probs"] for mr in model_runs]
    final_probs = np.mean(np.stack(probs_list, axis=0), axis=0)
    y_pred = np.argmax(final_probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))

    os.makedirs(ensemble_run_dir, exist_ok=True)
    save_json(
        {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "ensemble_method": ENSEMBLE_METHOD,
            "models": [mr["model_name"] for mr in model_runs],
        },
        os.path.join(ensemble_run_dir, "metrics_summary.json"),
    )

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.title("Ensemble Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(ensemble_run_dir, "confusion_matrix.png"))
    plt.close()

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    with open(os.path.join(ensemble_run_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    roc_auc = save_roc_artifacts(y_true, final_probs, class_names, ensemble_run_dir)

    print("\n🔥 ENSEMBLE RESULT 🔥")
    print({"accuracy": acc, "macro_f1": macro_f1, "weighted_f1": weighted_f1})
    return {
        "run_dir": ensemble_run_dir,
        "model_name": ENSEMBLE_NAME,
        "metrics": {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "roc_auc_macro": float(roc_auc["macro"]),
            "roc_auc_micro": float(roc_auc["micro"]),
        },
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": final_probs,
        "class_names": class_names,
        "model_path": None,
        "trainable_params": None,
        "non_trainable_params": None,
        "total_params": None,
    }


def save_comparison_summary(model_runs: List[Dict], ensemble_run: Optional[Dict] = None):
    rows = []
    for mr in model_runs:
        rows.append({
            "name": mr["model_name"],
            "type": "single",
            "accuracy": mr["metrics"]["accuracy"],
            "macro_f1": mr["metrics"]["macro_f1"],
            "weighted_f1": mr["metrics"]["weighted_f1"],
            "roc_auc_macro": mr["metrics"].get("roc_auc_macro"),
            "epochs": mr["epochs"],
            "pooling_mode": mr["metrics"].get("pooling_mode"),
            "trainable_params": mr.get("trainable_params"),
        })
    if ensemble_run is not None:
        rows.append({
            "name": ENSEMBLE_NAME,
            "type": "ensemble",
            "accuracy": ensemble_run["metrics"]["accuracy"],
            "macro_f1": ensemble_run["metrics"]["macro_f1"],
            "weighted_f1": ensemble_run["metrics"]["weighted_f1"],
            "roc_auc_macro": ensemble_run["metrics"].get("roc_auc_macro"),
            "epochs": None,
            "pooling_mode": None,
            "trainable_params": None,
        })

    os.makedirs(SUMMARY_DIR, exist_ok=True)
    save_json(rows, os.path.join(SUMMARY_DIR, "comparison_summary.json"))

    csv_path = os.path.join(SUMMARY_DIR, "comparison_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # simple accuracy comparison plot
    plt.figure(figsize=(12, 5))
    names = [r["name"] for r in rows]
    accs = [r["accuracy"] for r in rows]
    plt.bar(names, accs)
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(SUMMARY_DIR, "comparison_accuracy.png"))
    plt.close()

    return rows


# ========================= EVALUATION / PREDICTION =========================
def evaluate_saved_model(model_path: str, model_name_for_embeddings: str, pooling_mode: str = POOLING_MODE):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not model_name_for_embeddings:
        raise ValueError("Provide model_name_for_embeddings.")

    files, labels = scan_dataset(DATASET_PATH, debug=False)
    run_folder = os.path.dirname(model_path)

    le_path = os.path.join(run_folder, "label_encoder.pkl")
    scaler_path = os.path.join(run_folder, "scaler.pkl")
    if not os.path.exists(le_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("label_encoder.pkl and scaler.pkl must be present in the model folder.")

    le = load_pickle(le_path)
    scaler = load_pickle(scaler_path)
    model = tf.keras.models.load_model(model_path, compile=False)

    X = build_or_load_embeddings(model_name_for_embeddings, files, pooling_mode=pooling_mode)
    X = scaler.transform(X)
    y_true = le.transform(labels)

    probs = model.predict(X, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    class_names = list(le.classes_)

    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    out = os.path.join(run_folder, "eval_confusion_matrix.png")
    plt.savefig(out)
    plt.close()
    print("Saved eval confusion matrix to", out)


def predict_from_wav(model_path: str, wav_path: str, wav_model_name_for_embeddings: str, pooling_mode: str = POOLING_MODE):
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model not found")
    if not os.path.exists(wav_path):
        raise FileNotFoundError("WAV path not found")
    if not wav_model_name_for_embeddings:
        raise ValueError("Provide wav_model_name_for_embeddings.")

    run_folder = os.path.dirname(model_path)
    le_path = os.path.join(run_folder, "label_encoder.pkl")
    scaler_path = os.path.join(run_folder, "scaler.pkl")
    if not os.path.exists(le_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("label_encoder.pkl and scaler.pkl must be present in the model folder.")

    le = load_pickle(le_path)
    scaler = load_pickle(scaler_path)
    model = tf.keras.models.load_model(model_path, compile=False)

    emb = embed_single_wav(wav_path, wav_model_name_for_embeddings, pooling_mode=pooling_mode)
    emb = scaler.transform(emb)

    pred = model.predict(emb, verbose=0)[0]
    idx = int(np.argmax(pred))
    label = le.inverse_transform([idx])[0]
    print("Prediction:", label, f"({pred[idx] * 100:.1f}%)")
    return label, float(pred[idx])


# ========================= MAIN LOOP =========================
def run_experiments():
    if not TRANSFORMERS_AVAILABLE:
        raise RuntimeError("transformers and torch are not available in this environment.")

    files, labels = scan_dataset(DATASET_PATH, debug=True)
    train_idx, test_idx = make_split(labels)

    model_runs = []

    for model_name in MODELS_TO_RUN:
        print("\n====================================================")
        print(f"Preparing model: {model_name}")
        print(f"Pooling: {POOLING_MODE}")
        print(f"Augmentation: {USE_AUDIO_AUGMENTATION}")
        print("====================================================")

        if RUN_ABLATION_STUDY and model_name == MODELS_TO_RUN[0]:
            try:
                ablation = run_ablation_study(model_name, files, labels, train_idx, test_idx)
                ablation_dir = make_run_dir(prefix=f"ser_ablation_{model_name.replace('/', '_')}")
                save_json(
                    {"model_name": model_name, "pooling_ablation": ablation},
                    os.path.join(ablation_dir, "ablation_summary.json"),
                )
                plt.figure(figsize=(8, 4))
                plt.bar([x["pooling_mode"] for x in ablation], [x["accuracy"] for x in ablation])
                plt.ylabel("Accuracy")
                plt.title(f"Pooling Ablation: {model_name}")
                plt.tight_layout()
                plt.savefig(os.path.join(ablation_dir, "ablation_accuracy.png"))
                plt.close()
            except Exception as e:
                print("Ablation failed:", repr(e))

        if RUN_CROSS_VALIDATION:
            try:
                cv_summary = run_cross_validation(model_name, files, labels, pooling_mode=POOLING_MODE, n_splits=CV_SPLITS)
                if cv_summary is not None:
                    cv_dir = make_run_dir(prefix=f"ser_cv_{model_name.replace('/', '_')}")
                    save_json(cv_summary, os.path.join(cv_dir, "cross_validation.json"))
            except Exception as e:
                print("Cross-validation failed:", repr(e))

        for epochs in EPOCHS_TO_RUN:
            print("\n====================================================")
            print(f"Running model: {model_name}")
            print(f"Epochs: {epochs}")
            print(f"Pooling: {POOLING_MODE}")
            print("====================================================")
            try:
                run_info = train_for_model(
                    model_name=model_name,
                    epochs=epochs,
                    files=files,
                    labels=labels,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    pooling_mode=POOLING_MODE,
                )
                model_runs.append(run_info)
                print("Completed:", run_info["run_dir"])
                print(run_info["metrics"])
            except Exception as e:
                print("Training failed:", repr(e))

    ensemble_run = None
    if ENSEMBLE_ENABLED and len(model_runs) >= 2:
        ensemble_dir = make_run_dir(prefix=ENSEMBLE_NAME)
        ensemble_run = evaluate_ensemble(model_runs, ensemble_dir)

    save_comparison_summary(model_runs, ensemble_run)


if __name__ == "__main__":
    print("TRANSFORMERS AVAILABLE:", TRANSFORMERS_AVAILABLE)
    if TRANSFORMERS_AVAILABLE:
        try:
            print("CUDA AVAILABLE:", torch.cuda.is_available())
        except Exception:
            print("CUDA AVAILABLE: unknown")
    run_experiments()
