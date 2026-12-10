import re
from collections import Counter

import matplotlib.pyplot as plt

from src.data import load_split
from src.preprocess import for_baseline
from src.settings import LABELS


def frequent_words(frame, count=12):
    return {
        label: Counter(re.findall(r"[^\W\d_]{2,}", " ".join(frame.loc[frame.label == label, "text"].map(for_baseline)))).most_common(count)
        for label in LABELS
    }


def plots(frame):
    colors = ["#a73943", "#657384", "#0c705c"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#15372f"})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    axes[0].bar(["Olumsuz", "Nötr", "Olumlu"], frame.label.value_counts().reindex(LABELS), color=colors)
    axes[0].set(title="Sınıf dağılımı", ylabel="Yorum")
    axes[1].hist(frame.text.str.split().str.len(), bins=30, color="#0c705c")
    axes[1].set(title="Yorum uzunluğu", xlabel="Kelime")
    axes[2].hist(frame.text.str.len(), bins=30, color="#657384")
    axes[2].set(title="Yorum uzunluğu", xlabel="Karakter")
    return fig


def main():
    from src.settings import REPORTS

    path = REPORTS / "figures" / "eda.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    plots(load_split("train")).savefig(path, dpi=145)


if __name__ == "__main__":
    main()
