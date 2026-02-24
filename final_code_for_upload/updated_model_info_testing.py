#!/usr/bin/env python3
"""
Compute t-SNE embeddings of pre-logit activations for a Keras model and
save a 2D scatter plot.

Colour encodes source/class (e.g. real / sim_day / sim_night / other classes),
marker size & edge encode prediction correctness.
"""

import argparse
import os
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple, Iterable, Pattern

import matplotlib.colors as mcolors
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from tqdm import tqdm
from datetime import datetime
import re

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Visualise pre-logit activations of a Keras model with t-SNE."
    )
    parser.add_argument(
        "-m", "--model_path", required=True,
        help="Path to the trained Keras model (.h5 or SavedModel dir)."
    )
    parser.add_argument(
        "-i", "--input_image_path", required=True,
        help="Root path to evaluation images (class subfolders)."
    )
    parser.add_argument(
        "-o", "--output_path", required=True,
        help="Directory to save the output figure."
    )
    parser.add_argument(
        "-l", "--layer_name", default="dropout",
        help="Name of the pre-logit layer to extract activations from (default: 'dropout')."
    )
    parser.add_argument(
        "--img_size", type=int, nargs=2, default=(224, 224),
        metavar=("HEIGHT", "WIDTH"),
        help="Input image size (default: 224 224)."
    )
    parser.add_argument(
        "--run_type", choices=["gather", "load"], required=False
    )
    parser.add_argument(
        "--plot_type", choices=["full", "partial"], required=False, 
        default="full"
    )
    parser.add_argument(
        "--plot_file_name", type=str, required=False, default="all_class_activations_tsne.png"
    )
    return parser.parse_args()


def build_activation_model(model, layer_name: str) -> Model:
    """Return a model that outputs activations from the given layer name."""
    try:
        layer = model.get_layer(layer_name)
    except ValueError as exc:
        raise ValueError(
            f"Layer '{layer_name}' not found in model. "
            "Check the layer name or pass --layer_name explicitly."
        ) from exc

    return Model(inputs=model.input, outputs=layer.output)


def collect_activations(
    model: Model,
    activation_model: Model,
    eval_images_path: str,
    img_size: tuple[int, int],
) -> tuple[np.ndarray, List[str], List[str], List[bool]]:
    """
    Walk eval_images_path and collect activations, labels and correctness flags.

    Layout assumptions:
      - eval_images_path/
          deer/
              real/
              sim_day/
              sim_night/
          other_class_1/
              *.jpg|*.jpeg|*.png
          other_class_2/
              ...
    """
    class_folders = sorted(
        d for d in os.listdir(eval_images_path)
        if os.path.isdir(os.path.join(eval_images_path, d))
    )

    if not class_folders:
        raise RuntimeError(f"No class folders found in {eval_images_path!r}.")

    # Build class index mapping consistent with typical flow_from_directory
    class_names = sorted(class_folders)
    class_to_index: Dict[str, int] = {name: idx for idx, name in enumerate(class_names)}

    activations: List[np.ndarray] = []
    class_labels: List[str] = []
    source_labels: List[str] = []
    correct: List[bool] = []

    all_image_paths = []
    for cls in class_folders:
        class_path = os.path.join(eval_images_path, cls)
        # if cls == "deer":
        #     for src in ["real", "sim_day", "sim_night"]:
        #         src_path = os.path.join(class_path, src)
        #         if os.path.isdir(src_path):
        #             for fname in os.listdir(src_path):
        #                 if fname.lower().endswith((".jpg", ".jpeg", ".png")):
        #                     all_image_paths.append( ("deer", src, os.path.join(src_path, fname)) )
        if cls == "deer":
            # VALID_SRCS = {"real_deer", "sim_day_deer", "sim_night_deer", "inat_deer", "ct"}
            VALID_SRCS = {"real_deer", "sim_deer"}
            IMG_EXTS = (".jpg", ".jpeg", ".png")
            # Iterate immediate subdirectories under class_path
            for entry in os.scandir(class_path):
                if not entry.is_dir():
                    continue
                src = entry.name
                if src not in VALID_SRCS:
                    continue
                src_path = entry.path
                for fname in os.listdir(src_path):
                    if fname.lower().endswith(IMG_EXTS):
                        all_image_paths.append(("deer", src, os.path.join(src_path, fname)))
        if cls == "fox":
            # for src in ["real_fox", "sim_day_fox", "sim_night_fox","inat_fox"]:
            for src in ["real_fox", "sim_fox"]:
                src_path = os.path.join(class_path, src)
                if os.path.isdir(src_path):
                    for fname in os.listdir(src_path):
                        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                            all_image_paths.append( ("fox", src, os.path.join(src_path, fname)) )
        else:
            for fname in os.listdir(class_path):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    all_image_paths.append( (cls, cls, os.path.join(class_path, fname)) )
    for cls, src, img_path in tqdm(all_image_paths, desc="Collecting activations", unit="img"):

        img = load_img(img_path, target_size=img_size)
        x = img_to_array(img) / 255.0
        x = np.expand_dims(x, axis=0)

        pred = model.predict(x, verbose=0)
        act = activation_model.predict(x, verbose=0)

        true_class_index = class_to_index[cls]
        predicted_class = int(np.argmax(pred[0]))
        is_correct = predicted_class == true_class_index

        activations.append(act[0])
        class_labels.append(cls)
        source_labels.append(src)
        correct.append(is_correct)
    if not activations:
        raise RuntimeError(f"No images found under {eval_images_path!r}.")

    activations_array = np.array(activations)

    return activations_array, class_labels, source_labels, correct


def compute_tsne(activations: np.ndarray) -> np.ndarray:
    """PCA -> t-SNE pipeline with a simple progress bar."""
    n_features = activations.shape[1]
    n_components_pca = min(200, n_features)

    n_samples = activations.shape[0]
    base_perplexity = 30
    max_perplexity = max(5, min(base_perplexity, (n_samples - 1) // 3))

    with tqdm(total=2, desc="Dimensionality reduction", unit="step") as pbar:
        # Step 1: PCA
        pbar.set_postfix_str("PCA")
        pca = PCA(n_components=n_components_pca)
        pca_result = pca.fit_transform(activations)
        pbar.update(1)

        # Step 2: t-SNE
        pbar.set_postfix_str(f"t-SNE (perplexity={max_perplexity})")
        tsne = TSNE(
            n_components=2,
            random_state=42,
            perplexity=max_perplexity,
            max_iter=2000,
            init="random",
            learning_rate="auto",
        )
        tsne_result = tsne.fit_transform(pca_result)
        pbar.update(1)

    return tsne_result

def make_legend(ax, unique_sources, color_map: Dict[str, str]):
    """Create a clear, informative legend for colours and correctness markers."""
    # Colour legend: one entry per source/class
    colour_handles = [
        Patch(facecolor=color_map[src], edgecolor="none", label=src)
        for src in unique_sources
    ]

    # Marker legend: correct vs incorrect
    marker_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=10,
            markerfacecolor="grey",
            markeredgecolor="none",
            alpha=0.8,
            label="Correct",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=6,
            markerfacecolor="white",
            markeredgecolor="black",
            alpha=0.8,
            label="Incorrect",
        ),
    ]

    # First legend: sources/classes
    legend1 = ax.legend(
        handles=colour_handles,
        title="Source / Class",
        loc="upper right",
        frameon=True,
    )
    ax.add_artist(legend1)

    # Second legend: correctness markers
    ax.legend(
        handles=marker_handles,
        title="Prediction",
        loc="lower left",
        frameon=True,
    )

def make_unique_path(path: str) -> str:
    """
    If path exists, append _1, _2, ... before the file extension
    until a non-existing path is found.
    """
    if not os.path.exists(path):
        return path

    base, ext = os.path.splitext(path)
    i = 1
    while True:
        new_path = f"{base}_{i}{ext}"
        if not os.path.exists(new_path):
            return new_path
        i += 1

def plot_tsne(
    tsne_result: np.ndarray,
    source_labels: List[str],
    correct: List[bool],
    output_path: str,
    output_filename: str = "all_class_activations_tsne.png",
):
    """Create and save the t-SNE scatter plot with colour and correctness legend."""
    unique_sources = sorted(set(source_labels))
    # PALETTE_14 = [
    # "#1F78B4",  # blue
    # "#A6CEE3",  # light blue
    # "#33A02C",  # green
    # "#B2DF8A",  # light green
    # "#E31A1C",  # red
    # "#FB9A99",  # light red
    # "#FF7F00",  # orange
    # "#FDBF6F",  # light orange
    # "#6A3D9A",  # purple
    # "#CAB2D6",  # light purple
    # "#B15928",  # brown
    # "#FFFF99",  # light yellow
    # "#0072B2",  # strong blue (extra)
    # "#D55E00",  # vermillion (extra)
    # ]

    TAB20 = [
    "#1f77b4", "#aec7e8",  # blue
    "#ff7f0e", "#ffbb78",  # orange
    "#2ca02c", "#98df8a",  # green
    "#d62728", "#ff9896",  # red
    "#9467bd", "#c5b0d5",  # purple
    "#8c564b", "#c49c94",  # brown
    "#e377c2", "#f7b6d2",  # pink
    "#7f7f7f", "#c7c7c7",  # grey
    "#bcbd22", "#dbdb8d",  # yellow-green
    "#17becf", "#9edae5",  # cyan
    ]
    if len(unique_sources) > len(TAB20):
        raise ValueError(f"Need {len(unique_sources)} colours, but palette has only {len(TAB20)}.")
    color_map = {src: TAB20[i] for i, src in enumerate(unique_sources)}
    # Colour map for sources/classes
    # cmap = cm.get_cmap("tab20", len(unique_sources))
    # color_map: Dict[str, str] = {
    #     src: mcolors.to_hex(cmap(i)) for i, src in enumerate(unique_sources)
    # }

    # Marker size and style encode correctness
    sizes = [80 if c else 25 for c in correct]

    fig, ax = plt.subplots(figsize=(12, 10))

    for i, (x, y) in enumerate(tsne_result):
        ax.scatter(
            x,
            y,
            c=color_map[source_labels[i]],
            s=sizes[i],
            alpha=0.75,
            edgecolors="none" if correct[i] else "black",
            linewidths=0.5 if not correct[i] else 0.0,
        )

    ax.set_title("t-SNE of Pre-Logit Activations")
    ax.set_xticks([])
    ax.set_yticks([])

    make_legend(ax, unique_sources, color_map)

    fig.tight_layout()

    os.makedirs(output_path, exist_ok=True)
    out_path = os.path.join(output_path, output_filename)
    out_path = make_unique_path(out_path)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"Saved t-SNE plot to: {out_path}", flush=True)

def save_activations_npz(
    out_path,
    activations,
    class_labels,
    source_labels,
    correct,
    image_paths,
    model_name,
    layer_name,
):
    """
    Save activations + metadata to a compressed NPZ file.
    """

    metadata = {
        "model_name": model_name,
        "layer_name": layer_name,
        "date_saved": datetime.now().isoformat(),
        "num_samples": len(activations),
        "activation_dim": activations.shape[1],
    }

    np.savez_compressed(
        out_path,
        activations=activations.astype(np.float32),
        class_labels=np.array(class_labels),
        source_labels=np.array(source_labels),
        correct=np.array(correct, dtype=bool),
        image_paths=np.array(image_paths),
        metadata=np.array(metadata, dtype=object),
    )

def load_activations_npz(path):
    """
    Load activations + metadata from NPZ.
    """
    data = np.load(path, allow_pickle=True)

    activations = data["activations"]
    class_labels = data["class_labels"].tolist()
    source_labels = data["source_labels"].tolist()
    correct = data["correct"].tolist()
    image_paths = data["image_paths"].tolist()
    metadata = data["metadata"].item()  # dict

    return activations, class_labels, source_labels, correct, image_paths, metadata

def filter_for_plot(
    tsne_result: np.ndarray,
    source_labels: Sequence[str],
    correct: Sequence[bool],
    allowed_patterns: Optional[Iterable[Pattern[str]]] = None,
    ) -> Tuple[np.ndarray, List[str], List[bool]]:
    """
    Filter t-SNE points + metadata for plotting, keeping indices aligned.

    If allowed_labels is None, returns inputs unchanged (except labels/correct
    returned as lists).
    """
    if allowed_patterns is None:
        return tsne_result, list(source_labels), list(correct)

    if len(tsne_result) != len(source_labels) or len(source_labels) != len(correct):
        raise ValueError("Length mismatch between inputs")

    mask = np.fromiter(
        (any(p.search(lbl) for p in allowed_patterns) for lbl in source_labels),
        dtype=bool,
        count=len(source_labels),
    )

    tsne_f = tsne_result[mask]
    labels_f = [lbl for lbl, keep in zip(source_labels, mask) if keep]
    correct_f = [c for c, keep in zip(correct, mask) if keep]

    return tsne_f, labels_f, correct_f

def main():
    args = parse_args()

    if args.run_type == "gather" or args.run_type == None:

        print("Loading model...", flush=True)
        model = load_model(args.model_path)
        activation_model = build_activation_model(model, args.layer_name)

        print("Collecting activations...", flush=True)
        activations, class_labels, source_labels, correct = collect_activations(
            model=model,
            activation_model=activation_model,
            eval_images_path=args.input_image_path,
            img_size=tuple(args.img_size),
        )

        print(f"Collected activations for {len(activations)} images.", flush=True)
        
        save_activations_npz(args.output_path, activations, class_labels, source_labels, correct, args.input_image_path, args.model_path, args.layer_name)

        print("Done.", flush=True)
    elif args.run_type == "load":
        print("Loading collected activations...", flush=True)
        load_path = os.path.join(args.output_path, ".npz")
        activations, class_labels, source_labels, correct, image_paths, metadata = load_activations_npz(load_path)

    print("Running PCA + t-SNE (this can take a while)...", flush=True)
    tsne_result = compute_tsne(activations)

    print("Plotting and saving figure...", flush=True)
    if args.plot_type == "full" or args.plot_type == None:
        plot_tsne(
            tsne_result=tsne_result,
            source_labels=source_labels,
            correct=correct,
            output_path=args.output_path,
        )
    elif args.plot_type == "partial":

        plot_tsne(
            tsne_result=tsne_result,
            source_labels=source_labels,
            correct=correct,
            output_path=args.output_path,
        )
        
        patterns = [
            # re.compile(r"^sim_day_"),
            # re.compile(r"^sim_night_"),
            re.compile(r"^sim_"),
            re.compile(r"^real_"),
            re.compile(r"^ct$"),
            re.compile(r"^inat_")
        ]
        tsne_sub, labels_sub, correct_sub = filter_for_plot(tsne_result, source_labels, correct, allowed_patterns=patterns)

        plot_tsne(tsne_sub, 
                  labels_sub, 
                  correct_sub, 
                  args.output_path,
                  output_filename="partial_tsne_activations.png")




if __name__ == "__main__":
    # Ensure immediate flushing of prints in some environments
    sys.stdout.reconfigure(line_buffering=True)
    main()
