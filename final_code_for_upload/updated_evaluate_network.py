#!/usr/bin/env python3

import os
import argparse
import numpy as np

from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from tqdm import tqdm

CMAP = "cividis" # alternatives inc. "viridis", "magma", "coolwarm", "Greys" and "Blues"

def save_heatmap(matrix, class_labels, output_path, title, fmt=".2f", cmap=CMAP, mask=None):
    """Save a seaborn heatmap to output_path."""
    # Ensure output directory exists (if a directory is included)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Dynamic sizing for clarity with many classes
    plt.figure(figsize=(10 + len(class_labels) * 0.5, 8 + len(class_labels) * 0.4))

    ax = sns.heatmap(
        matrix,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_labels,
        yticklabels=class_labels,
        mask=mask,
        annot_kws={"color": "white", "ha": "center", "va": "center", "size": 12},
        cbar=True,
    )

    ax.set_title(title)
    ax.set_ylabel("True Labels")
    ax.set_xlabel("Predicted Labels")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

    print(f"Saved: {output_path}")


def count_non_hidden_files(path):
    """Count non-hidden files in a directory; returns None if dir doesn't exist."""
    try:
        return sum(1 for fn in os.listdir(path) if not fn.startswith("."))
    except FileNotFoundError:
        return None


def build_f1_diagonal_heatmap(cm_counts):
    """
    Build an NxN matrix with F1 on diagonal and NaN elsewhere,
    plus a mask suitable for seaborn to hide off-diagonals.
    """
    n = cm_counts.shape[0]
    tp = np.diag(cm_counts).astype(float)
    fp = cm_counts.sum(axis=0).astype(float) - tp
    fn = cm_counts.sum(axis=1).astype(float) - tp

    denom = (2 * tp + fp + fn)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=(denom != 0))

    f1_mat = np.full((n, n), np.nan, dtype=float)
    np.fill_diagonal(f1_mat, f1)

    # Mask everything except diagonal (mask=True means "hide")
    mask = np.ones((n, n), dtype=bool)
    np.fill_diagonal(mask, False)

    return f1_mat, mask, f1

def compute_trainval_counts_from_split(train_dir, class_labels, val_split, target_size=(224,224), batch_size=128):
    """
    Returns trainval_counts per class based on ImageDataGenerator(validation_split=...).
    trainval_images = train_count + val_count for each class.
    """
    if not (0.0 < val_split < 1.0):
        raise ValueError(f"val_split must be in (0,1) when using split-from-train. Got {val_split}")

    datagen = ImageDataGenerator(rescale=1.0/255.0, validation_split=val_split)

    train_gen = datagen.flow_from_directory(
        train_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        subset="training"
    )

    val_gen = datagen.flow_from_directory(
        train_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
        subset="validation"
    )

    # Count by class index
    train_counts_by_idx = np.bincount(train_gen.classes, minlength=len(train_gen.class_indices))
    val_counts_by_idx   = np.bincount(val_gen.classes,   minlength=len(val_gen.class_indices))

    # Align to *test_set* label order (your class_labels)
    trainval_counts = np.zeros(len(class_labels), dtype=int)
    for i, cname in enumerate(class_labels):
        if cname in train_gen.class_indices:
            idx = train_gen.class_indices[cname]
            trainval_counts[i] = int(train_counts_by_idx[idx] + val_counts_by_idx[idx])
        else:
            trainval_counts[i] = 0  # class absent from training dir

    return trainval_counts

def load_and_evaluate(
    model_path,
    data_dir,
    output_csv,
    confusion_matrix_dir,
    cm_file_name,
    training_data_dir,
    validation_data_dir,
    val_split,
    activation_layer_name="dropout",
):
    # Load the model
    model = load_model(model_path)
    print("Model loaded successfully.")

    # Probe model for activations (kept for your later use; not plotted here)
    try:
        activation_model = Model(inputs=model.input, outputs=model.get_layer(activation_layer_name).output)
        print(f"Activation layer: {activation_layer_name}")
    except Exception as e:
        activation_model = None
        print(f"Warning: could not create activation model from layer '{activation_layer_name}': {e}")

    # Prepare the test data
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_set = test_datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=128,
        # batch_size=64,
        class_mode="categorical",
        shuffle=False,
    )

    class_labels = list(test_set.class_indices.keys())
    num_classes = test_set.num_classes
    n_test_samples = test_set.samples

    print(f"Found {n_test_samples} test images across {num_classes} classes.")

    # Collect predictions and true labels (+ activations if possible)
    all_probs = []
    all_true = []
    all_activations = []

    for _ in tqdm(range(len(test_set))):
        X, y = next(test_set)
        all_true.append(y)

        probs = model.predict(X, verbose=0)
        all_probs.append(probs)

        if activation_model is not None:
            acts = activation_model.predict(X, verbose=0)
            all_activations.append(acts)

    probs = np.concatenate(all_probs, axis=0)
    true_onehot = np.concatenate(all_true, axis=0)

    pred_idx = np.argmax(probs, axis=1)
    true_idx = np.argmax(true_onehot, axis=1)

    # Headline overall accuracy
    overall_accuracy = float(np.mean(pred_idx == true_idx))

    # Confusion matrices
    cm_counts = confusion_matrix(true_idx, pred_idx, labels=list(range(num_classes)))
    cm_recall = confusion_matrix(true_idx, pred_idx, labels=list(range(num_classes)), normalize="true")  # row norm
    cm_precision = confusion_matrix(true_idx, pred_idx, labels=list(range(num_classes)), normalize="pred")  # col norm

    # Ensure output directory exists
    os.makedirs(confusion_matrix_dir, exist_ok=True)

    # Save Recall (row-normalised) CM
    save_heatmap(
        cm_recall,
        class_labels,
        os.path.join(confusion_matrix_dir, f"cm_recall_row_normalized_{cm_file_name}.png"),
        title="Confusion Matrix (Row-normalized = Recall)",
        fmt=".2f",
    )

    # Save Precision (column-normalised) CM
    save_heatmap(
        cm_precision,
        class_labels,
        os.path.join(confusion_matrix_dir, f"cm_precision_col_normalized_{cm_file_name}.png"),
        title="Confusion Matrix (Column-normalized = Precision)",
        fmt=".2f",
    )

    # Save F1 diagonal heatmap
    f1_mat, f1_mask, f1_per_class = build_f1_diagonal_heatmap(cm_counts)
    save_heatmap(
        f1_mat,
        class_labels,
        os.path.join(confusion_matrix_dir, f"cm_f1_diagonal_{cm_file_name}.png"),
        title="F1 Score (Diagonal Heatmap)",
        fmt=".2f",
        mask=f1_mask,
    )

    # Per-class metrics from counts
    tp = np.diag(cm_counts).astype(float)
    fp = cm_counts.sum(axis=0).astype(float) - tp
    fn = cm_counts.sum(axis=1).astype(float) - tp
    tn = cm_counts.sum().astype(float) - (tp + fp + fn)

    # Recall = TP/(TP+FN)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=((tp + fn) != 0))
    # Precision = TP/(TP+FP)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=((tp + fp) != 0))
    # F1 already computed; keep consistent
    f1 = f1_per_class

    total_test_per_class = cm_counts.sum(axis=1).astype(int)

    # Training+validation image counts per class
    if validation_data_dir:
        # Old behaviour: count from two explicit directories
        trainval_counts = np.zeros(num_classes, dtype=int)
        missing_trainval = []
        for i, cname in enumerate(class_labels):
            n_train = count_non_hidden_files(os.path.join(training_data_dir, cname))
            n_val = count_non_hidden_files(os.path.join(validation_data_dir, cname))
            if n_train is None or n_val is None:
                missing_trainval.append(cname)
                trainval_counts[i] = 0
            else:
                trainval_counts[i] = int(n_train + n_val)
    else:
        # New behaviour: split training_data_dir into train/val and count from generators
        trainval_counts = compute_trainval_counts_from_split(
            training_data_dir,
            class_labels=class_labels,
            val_split=val_split,               # passed into load_and_evaluate
            target_size=(224, 224),
            batch_size=128,
        )

    # Save per-class results to CSV (kept, but expanded)
    # Save per-class metrics to CSV
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)

    with open(output_csv, "w", encoding="utf-8") as fcsv:
        fcsv.write(
            "class_name,"
            "test_images,"
            "trainval_images,"
            "precision,"
            "recall,"
            "f1,"
            "accuracy_per_class,"
            "tp,fp,fn,tn\n"
        )

        total_samples = cm_counts.sum().astype(float)

        for i, cname in enumerate(class_labels):
            tp_i = tp[i]
            fp_i = fp[i]
            fn_i = fn[i]
            tn_i = tn[i]

            denom_acc = tp_i + fp_i + fn_i + tn_i
            acc_i = (tp_i + tn_i) / denom_acc if denom_acc > 0 else 0.0

            fcsv.write(
                f"{cname},"
                f"{total_test_per_class[i]},"
                f"{trainval_counts[i]},"
                f"{precision[i]:.6f},"
                f"{recall[i]:.6f},"
                f"{f1[i]:.6f},"
                f"{acc_i:.6f},"
                f"{int(tp_i)},"
                f"{int(fp_i)},"
                f"{int(fn_i)},"
                f"{int(tn_i)}\n"
            )

    # Save headline + per-class results to TXT
    headline_csv = os.path.splitext(output_csv)[0] + "_headline_accuracy.csv"

    with open(headline_csv, "w", encoding="utf-8") as f:
        f.write("metric,value\n")
        f.write(f"overall_accuracy,{overall_accuracy:.6f}\n")
        f.write(f"balanced_accuracy,{np.mean(recall):.6f}\n")
        f.write(f"macro_f1,{np.mean(f1):.6f}\n")

    print(f"Saved per-class CSV to: {output_csv}")
    print(f"Saved plots to directory: {confusion_matrix_dir}")

def derive_eval_paths(model_path, data_path):
    model_path = Path(model_path)
    pathed_data_path = Path(data_path)
    if "inat" in data_path:
        cm_file_name = pathed_data_path.parent.parent.name
    else:
        cm_file_name = pathed_data_path.parent.name 

    final_dir = model_path.parent                 # .../RN101V2_real_only/final
    run_name = model_path.parent.parent.name      # RN101V2_real_only

    output_csv = final_dir / f"{run_name}_test_class_accuracies_{cm_file_name}.csv"
    # cm_dir = final_dir / f"{run_name}_test_confusion_matrix"
    cm_dir = final_dir

    return output_csv, cm_dir, cm_file_name

def main():
    parser = argparse.ArgumentParser(description="Load and evaluate a model on a dataset.")
    parser.add_argument("-m", "--model_path", required=True, help="Path to the model file.")
    parser.add_argument("-d", "--data_dir", required=True, help="Path to the test data directory.")
    parser.add_argument("-o", "--output_csv", default=None, help="Path to the output CSV file.")
    parser.add_argument("-cm_dir", "--cm_dir", default=None, help="Directory to write CM plots into.")
    parser.add_argument("-td", "--training_data_dir", required=True, help="Path to the training data directory.")
    parser.add_argument("-vd", "--validation_data_dir", required=False, help="Path to the validation data directory.")
    parser.add_argument("--val_split", type=float, default=0.2, help="Fraction of training_data_dir to treat as validation if validation_data_dir is not set (e.g. 0.2).")
    parser.add_argument(
        "--activation_layer",
        default="dropout",
        help="Layer name to extract activations from (optional; not used for plots here).",
    )
    args = parser.parse_args()

    output_csv, cm_dir, cm_file_name = derive_eval_paths(args.model_path, args.data_dir)

    load_and_evaluate(
        args.model_path,
        args.data_dir,
        output_csv,
        cm_dir,
        cm_file_name,
        args.training_data_dir,
        args.validation_data_dir,
        args.val_split,
        activation_layer_name=args.activation_layer,
    )


if __name__ == "__main__":
    main()
