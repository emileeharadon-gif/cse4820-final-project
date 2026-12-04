"""Shared helpers for demo_part1.ipynb and demo_part2.ipynb.

Both notebooks import this file so they show the SAME test clips and load the
data the same way. Nothing here needs editing during the demo.

    from demo_clips import *
"""

import sys
from pathlib import Path

import numpy as np

SAMPLE_RATE = 22050
CLIP_SECONDS = 5.0
N_DEMO_CLIPS = 4


def find_root():
    """The repo's top folder (the one that contains models/ and results/).

    Looks next to this file first, then at the folder the notebook was started from.
    """
    starts = [Path(__file__).resolve().parent, Path.cwd().resolve()]
    for start in starts:
        for folder in [start, *start.parents]:
            if (folder / "models").is_dir() and (folder / "results").is_dir():
                return folder
    raise SystemExit(
        "Can't find the repo folder (the one with models/ and results/).\n"
        f"demo_clips.py is in: {starts[0]}\n"
        "Move demo_clips.py and the notebooks into the repo's top folder and try again."
    )


ROOT = find_root()
sys.path.insert(0, str(ROOT / "models"))  # lets the notebooks reuse logreg.py, rf.py, cnn_common.py


def load_features():
    """Load data/processed/features.npz + config.json. Returns (data dict, config dict, species names)."""
    import json
    path = ROOT / "data" / "processed" / "features.npz"
    if not path.is_file():
        raise SystemExit(f"Put features.npz in {path.parent} (the shared Drive file).")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    config = json.loads((ROOT / "data" / "processed" / "config.json").read_text())
    names = [n for n, _ in sorted(config["label_map"].items(), key=lambda kv: kv[1])]
    return data, config, names


def pick_demo_clips(data, n=N_DEMO_CLIPS, offset=0):
    """Pick n test clips from n different species. No randomness, so every laptop shows the same clips.

    offset=1, 2, ... moves to different clips of the same species if you want to try others live.
    These clips are chosen without looking at any model's predictions.
    """
    test = np.flatnonzero(data["split"] == "test")
    species = np.unique(data["y"][test])
    chosen = species[np.linspace(0, len(species) - 1, n).round().astype(int)]
    clips = []
    for s in chosen:
        members = test[data["y"][test] == s]
        clips.append(int(members[(len(members) // 2 + offset) % len(members)]))
    return clips


def clip_audio(data, index):
    """The 5-second waveform for one clip, or None if the MP3 isn't on this computer (audio is optional)."""
    path = ROOT / "data" / "raw" / "avian-vocalizations-partitioned-data" / "audio" / str(data["recording_id"][index])
    if not path.is_file():
        return None
    try:
        import librosa
    except ImportError:
        return None
    same = np.flatnonzero(data["recording_id"] == data["recording_id"][index])
    rank = int(np.flatnonzero(same == index)[0])  # clips are stored in time order within a recording
    try:
        wave, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, offset=rank * CLIP_SECONDS, duration=CLIP_SECONDS)
    except Exception:  # a broken MP3 must never stop the demo
        return None
    return wave if wave.size else None


def train_baselines(data, config):
    """Retrain LogReg and Random Forest with the settings saved in results/*.json (takes a few seconds)."""
    import json
    from logreg import build as build_logreg
    from rf import build as build_rf

    train = data["split"] == "train"
    x, y = data["mfcc_pooled"][train], data["y"][train]
    saved = {m: json.loads((ROOT / "results" / f"{m}_results.json").read_text()) for m in ("logreg", "rf")}
    logreg = build_logreg(saved["logreg"]["best_params"]["C"], config["seed"]).fit(x, y)
    forest = build_rf(saved["rf"]["best_params"], config["seed"]).fit(x, y)
    return {"Logistic regression": logreg, "Random forest": forest}


def predict_baselines(models, data, index):
    """{model name: (predicted label, confidence)} for one clip."""
    x = data["mfcc_pooled"][[index]]
    out = {}
    for name, model in models.items():
        probs = model.predict_proba(x)[0]
        out[name] = (int(probs.argmax()), float(probs.max()))
    return out


def show_clip(data, names, index, predictions, play_audio=True):
    """Spectrogram of one clip, then a table of what each model predicted vs the truth."""
    import matplotlib.pyplot as plt
    from IPython.display import Audio, Markdown, display

    truth = int(data["y"][index])
    fig, ax = plt.subplots(figsize=(8, 2.8))
    shown = ax.imshow(data["logmel"][index], origin="lower", aspect="auto", cmap="magma",
                      extent=(0, CLIP_SECONDS, 0, data["logmel"].shape[1]))
    ax.set_title(f"Test clip {index}: true species = {names[truth]}")
    ax.set_xlabel("time (seconds)")
    ax.set_ylabel("mel frequency")
    fig.colorbar(shown, ax=ax, label="dB")
    fig.tight_layout()
    plt.show()
    rows = ["| Model | Predicted species | Confidence | |", "|---|---|---:|:-:|"]
    for model, (label, confidence) in predictions.items():
        rows.append(f"| {model} | {names[label]} | {confidence:.0%} | {'✅' if label == truth else '❌'} |")
    display(Markdown("\n".join(rows)))
    if play_audio:
        wave = clip_audio(data, index)
        if wave is not None:
            display(Audio(wave, rate=SAMPLE_RATE))


def results_table(models=("logreg", "rf", "cnnmax", "cnn")):
    """Markdown table of the saved test results for all four models (read from results/*.json)."""
    import json
    labels = {"logreg": "Logistic regression", "rf": "Random forest",
              "cnnmax": "CNN with max pooling", "cnn": "CNN without pooling"}
    rows = ["| Model | Test accuracy | Test macro F1 |", "|---|---:|---:|"]
    for m in models:
        r = json.loads((ROOT / "results" / f"{m}_results.json").read_text())
        rows.append(f"| {labels[m]} | {r['accuracy']:.2%} | {r['macro_f1']:.3f} |")
    return "\n".join(rows)
