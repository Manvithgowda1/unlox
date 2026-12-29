"""RNN minor project: human activity recognition from smartphone sensor sequences (UCI HAR).

Run:  pip install tensorflow numpy matplotlib scikit-learn
      python rnn_project.py
The dataset (about 60 MB) is downloaded automatically. Each finished run is cached in
outputs/results.json, so the script can be stopped and restarted.
Delete the outputs folder to train everything from scratch.
"""
import json
import os
import time
import urllib.request
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from tensorflow.keras import layers

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/HAR_Smartphones.zip"
ROOT, OUT = "UCI HAR Dataset", "outputs"
CHANNELS = [f"{s}_{a}" for s in ("total_acc", "body_acc", "body_gyro") for a in "xyz"]
CLASSES = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Laying"]
VAL_SUBJECTS = [3, 14, 19, 23, 27]
MODELS = ["MLP", "RNN", "LSTM", "GRU"]
SEEDS = [0, 1, 2]
os.makedirs(OUT, exist_ok=True)

# ---------- data ----------
if not os.path.exists(ROOT):
    urllib.request.urlretrieve(URL, "har.zip")
    zipfile.ZipFile("har.zip").extractall(".")


def load(split):
    X = np.stack([np.loadtxt(f"{ROOT}/{split}/Inertial Signals/{c}_{split}.txt",
                             dtype="float32") for c in CHANNELS], axis=2)
    y = np.loadtxt(f"{ROOT}/{split}/y_{split}.txt", dtype=int) - 1
    subject = np.loadtxt(f"{ROOT}/{split}/subject_{split}.txt", dtype=int)
    return X, y, subject


X_all, y_all, s_all = load("train")
X_test, y_test, s_test = load("test")
is_val = np.isin(s_all, VAL_SUBJECTS)  # split by person, never by window
X_train, y_train = X_all[~is_val], y_all[~is_val]
X_val, y_val = X_all[is_val], y_all[is_val]
assert not set(s_all[~is_val]) & set(s_all[is_val]) and not set(s_all) & set(s_test)
mean, std = X_train.mean((0, 1)), X_train.std((0, 1))  # training data only
X_train, X_val, X_test = [(a - mean) / std for a in (X_train, X_val, X_test)]


# ---------- models ----------
def build(kind, length, n_channels, units, dropout):
    inp = layers.Input((length, n_channels))
    if kind == "MLP":  # non-recurrent baseline
        x = layers.Flatten()(inp)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(64, activation="relu")(x)
    else:
        cell = {"RNN": layers.SimpleRNN, "LSTM": layers.LSTM, "GRU": layers.GRU}[kind]
        x = cell(units)(inp)
        x = layers.Dropout(dropout)(x)
    return tf.keras.Model(inp, layers.Dense(6, activation="softmax")(x))


def input_gradients(model, X, y):
    """Mean gradient norm of the loss with respect to the input at each time step."""
    x = tf.convert_to_tensor(X[::10])
    with tf.GradientTape() as tape:
        tape.watch(x)
        loss = tf.reduce_sum(tf.keras.losses.sparse_categorical_crossentropy(
            y[::10], model(x, training=False)))
    return np.linalg.norm(tape.gradient(loss, x).numpy(), axis=2).mean(0).tolist()


RESULTS = f"{OUT}/results.json"
results = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}


def run(name, kind, seed=0, units=64, length=128, dropout=0.3, clip=1.0,
        channels=None, shuffle_time=False):
    if name in results:
        return results[name]
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)

    def prep(X):
        X = X[:, -length:, :]
        if channels is not None:
            X = X[:, :, channels]
        if shuffle_time:  # same random reordering of time steps for every window
            X = X[:, np.random.RandomState(42).permutation(length), :]
        return X

    tr, va, te = prep(X_train), prep(X_val), prep(X_test)
    model = build(kind, length, tr.shape[2], units, dropout)
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-3, global_clipnorm=clip),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5),
        tf.keras.callbacks.EarlyStopping(patience=7, restore_best_weights=True),
    ]
    start = time.time()
    h = model.fit(tr, y_train, validation_data=(va, y_val), epochs=30, batch_size=128,
                  callbacks=callbacks, verbose=0)
    r = {"params": int(model.count_params()), "epochs": len(h.history["loss"]),
         "loss": h.history["loss"], "val_loss": h.history["val_loss"],
         "val_acc": h.history["val_accuracy"]}
    for split, X, y in (("val", va, y_val), ("test", te, y_test)):
        pred = model.predict(X, batch_size=512, verbose=0).argmax(1)
        r[split] = {"acc": float(accuracy_score(y, pred)),
                    "f1": float(f1_score(y, pred, average="macro"))}
    if seed == 0:
        np.save(f"{OUT}/pred_{name}.npy", pred)
        r["grad"] = input_gradients(model, te, y_test)
    r["seconds"] = time.time() - start
    results[name] = r
    json.dump(results, open(RESULTS, "w"))
    print(f"{name:22s} val F1 {r['val']['f1']:.3f}  test F1 {r['test']['f1']:.3f}  "
          f"epochs {r['epochs']}  {r['seconds']:.0f}s", flush=True)
    return r


def main():
    # 1. hidden-size search, decided on validation macro-F1 only
    best = {"MLP": 64}
    for kind in MODELS[1:]:
        scores = {u: run(f"{kind}_u{u}_s0", kind, units=u)["val"]["f1"] for u in (32, 64)}
        best[kind] = max(scores, key=scores.get)

    # 2. main comparison over three seeds
    for kind in MODELS:
        for s in SEEDS:
            run(f"{kind}_u{best[kind]}_s{s}", kind, seed=s, units=best[kind])

    # 3. sequence-length study (last 32 or 64 readings of each window)
    for length in (32, 64):
        for kind in MODELS:
            run(f"{kind}_len{length}", kind, units=best[kind], length=length)

    # 4. ablations
    for kind in ["RNN", "LSTM"]:
        run(f"{kind}_noclip", kind, units=best[kind], clip=None)
        run(f"{kind}_nodrop", kind, units=best[kind], dropout=0.0)
    run("LSTM_acc_only", "LSTM", units=best["LSTM"], channels=list(range(6)))
    run("LSTM_gyro_only", "LSTM", units=best["LSTM"], channels=[6, 7, 8])
    for kind in ["MLP", "LSTM"]:
        run(f"{kind}_shuffled", kind, units=best[kind], shuffle_time=True)
    report(best)


def report(best):
    summary = {"best_units": best, "main": {},
               "sizes": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
               "class_counts": {s: np.bincount(y, minlength=6).tolist() for s, y in
                                (("train", y_train), ("val", y_val), ("test", y_test))}}
    for kind in MODELS:
        runs = [results[f"{kind}_u{best[kind]}_s{s}"] for s in SEEDS]
        summary["main"][kind] = {m: [float(np.mean([r["test"][m] for r in runs])),
                                     float(np.std([r["test"][m] for r in runs]))]
                                 for m in ("acc", "f1")}
        summary["main"][kind]["params"] = runs[0]["params"]
    preds = {k: np.load(f"{OUT}/pred_{k}_u{best[k]}_s0.npy") for k in MODELS}
    summary["per_class_f1"] = {k: f1_score(y_test, p, average=None).round(3).tolist()
                               for k, p in preds.items()}
    top = max(MODELS[1:], key=lambda k: results[f"{k}_u{best[k]}_s0"]["val"]["f1"])
    cm = confusion_matrix(y_test, preds[top])
    summary["selected_on_val"], summary["confusion"] = top, cm.tolist()
    summary["subject_acc"] = {int(s): float((preds[top][s_test == s] == y_test[s_test == s]).mean())
                              for s in np.unique(s_test)}
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)

    def save(name):
        plt.tight_layout()
        plt.savefig(f"{OUT}/{name}.png", dpi=170)
        plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(9, 3.8), sharex=True, sharey=True)
    for c, ax in enumerate(axes.ravel()):
        ax.plot(X_train[np.where(y_train == c)[0][5], :, 3:6], lw=0.8)
        ax.set_title(CLASSES[c], fontsize=9)
    fig.supxlabel("time step (50 Hz)", fontsize=9)
    fig.supylabel("body acc. (scaled)", fontsize=9)
    save("fig_data")

    fig, axes = plt.subplots(1, 4, figsize=(10, 2.6), sharey=True)
    for ax, k in zip(axes, MODELS):
        r = results[f"{k}_u{best[k]}_s0"]
        ax.plot(r["loss"], label="train")
        ax.plot(r["val_loss"], label="validation")
        ax.set_title(k)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy")
    axes[0].legend()
    save("fig_curves")

    plt.figure(figsize=(6, 3))
    for k in MODELS:
        vals = [results[f"{k}_len32"], results[f"{k}_len64"], results[f"{k}_u{best[k]}_s0"]]
        plt.plot([32, 64, 128], [r["test"]["f1"] for r in vals], "o-", label=k)
    plt.xlabel("sequence length (time steps)")
    plt.ylabel("test macro-F1")
    plt.legend()
    save("fig_length")

    plt.figure(figsize=(7, 3))
    for k in MODELS[1:]:
        g = np.array(results[f"{k}_u{best[k]}_s0"]["grad"])
        plt.semilogy(np.arange(127, -1, -1), g / g.max() + 1e-12, label=k)
    plt.gca().invert_xaxis()
    plt.xlabel("steps before the end of the window")
    plt.ylabel("relative gradient norm")
    plt.legend()
    save("fig_gradients")

    plt.figure(figsize=(4.8, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(6):
        for j in range(6):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks(range(6), CLASSES, rotation=45, ha="right")
    plt.yticks(range(6), CLASSES)
    plt.xlabel("predicted")
    plt.ylabel("actual")
    plt.title(f"{top}, test set")
    save("fig_confusion")

    # representative failures: the most frequent confusion
    off = cm.copy()
    np.fill_diagonal(off, 0)
    a, b = np.unravel_index(off.argmax(), off.shape)
    wrong = np.where((y_test == a) & (preds[top] == b))[0]
    right = np.where((y_test == a) & (preds[top] == a))[0]
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.4), sharey=True)
    for ax, i, title in zip(axes, [right[0], wrong[0], wrong[len(wrong) // 2]],
                            ["correct", "misclassified", "misclassified"]):
        ax.plot(X_test[i, :, 0:3], lw=0.9)
        ax.set_title(f"{CLASSES[a]}: {title}", fontsize=9)
    axes[0].set_ylabel("total acc. (scaled)")
    save("fig_failures")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
