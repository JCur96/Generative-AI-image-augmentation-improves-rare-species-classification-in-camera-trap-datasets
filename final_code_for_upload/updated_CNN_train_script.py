#!/usr/bin/env python3

import timeit
import os
import random
import numpy as np
import pandas as pd
import argparse
from sklearn.metrics import confusion_matrix


os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # 0=all, 1=INFO, 2=WARNING, 3=ERROR only
os.environ["ABSL_LOGGING_MIN_LEVEL"] = "2"  # 0=info, 1=warning, 2=error

import tensorflow as tf
from tensorflow.keras.applications import (ResNet152V2, ResNet50V2, InceptionV3, 
    ResNet101V2, EfficientNetV2S, EfficientNetV2M, ConvNeXtTiny, InceptionResNetV2, VGG19)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model, model_from_json, clone_model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.callbacks import LearningRateScheduler, ModelCheckpoint, Callback, EarlyStopping, BackupAndRestore
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers.schedules import ExponentialDecay

from pathlib import Path

from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

import warnings
warnings.filterwarnings(
    "ignore",
    message="Your `PyDataset` class should call `super().__init__`"
)

# -----------------------------
# Argument Parsing
# -----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("-tnd", "--train_dir", type=str, required=True)
parser.add_argument("-ttd", "--test_dir", type=str, required=False)
parser.add_argument("-vs", "--val_split", type=float, required=False)
parser.add_argument("-sp", "--base_save_path", type=str, required=True)
parser.add_argument("-m", "--model", choices=["RN152V2", "RN50V2", "RN101V2", "INCV3", "EFFV2S", "EFFV2M", "CNXT_TINY", "INCRESV2", "VGG19"], required=True)
parser.add_argument("--run_name", type=str, default=None)
# parser.add_argument("-mspf", "--model_save_path_final", type=str, required=True)
# parser.add_argument("-mspi", "--model_save_path_interim", type=str, required=True)
# parser.add_argument("-hsp", "--history_save_path", type=str, required=True)
# parser.add_argument("-casp", "--class_accuracy_save_path", type=str, required=True)
# New: reproducibility
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

print(args.train_dir)

# maybe we make some attempt at donig dynamic save paths, as writing these out is becoming a real pain in the ass
def derive_paths(args):
    base = Path(args.base_save_path)

    # Name based on dataset folder + model unless overridden
    dataset_name = Path(args.train_dir).resolve().name
    run_name = args.run_name or f"{args.model}_{dataset_name}"

    run_dir = base / run_name
    paths = {
        "run_name": run_name,
        "run_dir": run_dir,
        "interim_dir": run_dir / "interim",
        "final_dir": run_dir / "final",
        "model_interim": (run_dir / "interim" / "model.keras"),   # or .h5/.pt
        "model_final": (run_dir / "final" / "model.keras"),
        "epoch_metrics": (run_dir / "epoch_metrics.csv"),
        "class_accuracies": (run_dir / "final" / "class_accuracies.csv"),
    }

    # Ensure directories exist
    paths["interim_dir"].mkdir(parents=True, exist_ok=True)
    paths["final_dir"].mkdir(parents=True, exist_ok=True)

    return paths

paths = derive_paths(args)
model_save_path_final = paths["model_final"]
model_save_path_interim = paths["model_interim"]
history_save_path = paths["epoch_metrics"]
class_accuracy_save_path = paths["class_accuracies"]
# run_save_name = f"{args.model}_{os.path.basename(args.train_dir)}"
# interim_save_path = f"{args.base_save_path}/interim"
# final_save_path = f"{args.base_save_path}/final"

# model_save_path_final = final_save_path + "/" + run_save_name
# model_save_path_interim = interim_save_path + "/" + run_save_name
# history_save_path = f"{args.base_save_path}/{run_save_name}_epoch_metrics.csv"
# class_accuracy_save_path = f"{final_save_path}/{run_save_name}_class_accuracies.csv"
# -----------------------------
# Reproducibility (best-effort)
# -----------------------------
os.environ["PYTHONHASHSEED"] = str(args.seed)
random.seed(args.seed)
np.random.seed(args.seed)
tf.keras.utils.set_random_seed(args.seed)

# Optional: makes some ops deterministic (may reduce performance; not always supported on all ops)
try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass


MODEL_CONFIG = {
    "RN152V2": {
        "backbone_ctor": ResNet152V2,
        "head": {"mlp_units": [30, 38], "weight_decay": 0.0006684067521277123},
        "lr": {"type": "exp", "initial": 1e-3, "steps": 10000, "rate": 0.9, "staircase": True},
        "opt": {"type": "RMSprop", "kwargs": {"momentum": 0.00006574433273349074}},
        "epochs": 42,
        "callbacks" : {"early_stopping": { "monitor": "val_accuracy", "patience": 10, "mode": "max", "restore_best_weights": True }},
    },
    "RN50V2": {
        "backbone_ctor": ResNet50V2,
        "head": {"mlp_units": [108], "weight_decay": 0.0007650438918298714},
        "lr": {"type": "exp", "initial": 1e-3, "steps": 10000, "rate": 0.9, "staircase": True},
        "opt": {"type": "Adam", "kwargs": {}},
        "epochs": 42,
    },
    "INCV3": {
        "backbone_ctor": InceptionV3,
        "head": {"mlp_units": [], "weight_decay": None},
        "lr": {"type": "piecewise"},
        "opt": {"type": "Adam", "kwargs": {}},
        "epochs": 42,
        "callbacks" : {"early_stopping": { "monitor": "val_accuracy", "patience": 10, "mode": "max", "restore_best_weights": True }},
    },
    "RN101V2": {
    "backbone_ctor": ResNet101V2,
    "head": {"mlp_units": [256], "weight_decay": 1e-4},
    "lr": {"type": "exp", "initial": 8e-4, "steps": 10000, "rate": 0.9, "staircase": True},
    "opt": {"type": "Adam", "kwargs": {}},
    "epochs": 42,
    "callbacks": {"use_piecewise_lr": False},
    },
    "EFFV2S": {
        "backbone_ctor": EfficientNetV2S,
        "head": {"mlp_units": [256], "weight_decay": 1e-4},
        "lr": {"type": "exp", "initial": 6e-4, "steps": 10000, "rate": 0.9, "staircase": True},
        "opt": {"type": "Adam", "kwargs": {}},
        "epochs": 42,
        "callbacks": {"use_piecewise_lr": False},
    },
    "EFFV2M": {
    "backbone_ctor": EfficientNetV2M,
    "head": {"mlp_units": [384, 256], "weight_decay": 1e-4},
    "lr": {"type": "exp", "initial": 4e-4, "steps": 10000, "rate": 0.9, "staircase": True},
    "opt": {"type": "Adam", "kwargs": {}},
    "epochs": 42,
    "callbacks": {"use_piecewise_lr": False},
    },
    "CNXT_TINY": {
    "backbone_ctor": ConvNeXtTiny,
    "head": {"mlp_units": [256], "weight_decay": 1e-4},
    "lr": {"type": "exp", "initial": 4e-4, "steps": 10000, "rate": 0.9, "staircase": True},
    "opt": {"type": "Adam", "kwargs": {}},
    "epochs": 42,
    "callbacks": {"use_piecewise_lr": False},
    },
    # "INCRESV2": {
    # "backbone_ctor": InceptionResNetV2,
    # "head": {"mlp_units": [256], "weight_decay": 1e-4},
    # "lr": {"type": "exp", "initial": 4e-4, "steps": 10000, "rate": 0.9, "staircase": True},
    # "opt": {"type": "Adam", "kwargs": {}},
    # "epochs": 42,
    # "callbacks": {"use_piecewise_lr": False},
    # },
    "INCRESV2": {
    "backbone_ctor": InceptionResNetV2,
    "head": { "mlp_units": [256], "weight_decay": 0.0 },
    "opt": { "type": "RMSprop", "kwargs": { "momentum": 0.9 } },
    "lr": { "type": "constant", "initial": 0.0045 },
    "epochs": 200,
    "callbacks": {
        "early_stopping": { "monitor": "val_accuracy", "patience": 10, "mode": "max", "restore_best_weights": True }
        },
    },
}


# -----------------------------
# Callbacks
# -----------------------------
class LrLogger(tf.keras.callbacks.Callback):
    """Robust learning-rate logger (works for constants and schedules)."""
    def on_epoch_end(self, epoch, logs=None):
        opt = self.model.optimizer
        try:
            lr = opt.learning_rate
            # If it's a schedule, evaluate it at current iteration
            if callable(lr):
                lr_val = float(lr(opt.iterations).numpy())
            else:
                lr_val = float(tf.convert_to_tensor(lr).numpy())
            print(f"Epoch {epoch + 1}: Learning rate is {lr_val:.8f}")
        except Exception as e:
            print(f"Epoch {epoch + 1}: Learning rate could not be read ({e})")


class PerClassAccuracy(Callback):
    def on_epoch_end(self, epoch, logs=None):
        predictions = np.argmax(self.model.predict(test_set, verbose=0), axis=1)
        true_classes = test_set.classes

        conf_matrix = confusion_matrix(
            true_classes,
            predictions,
            labels=list(range(num_classes))
        )

        class_counts = conf_matrix.sum(axis=1).astype(np.float64)
        correct = conf_matrix.diagonal().astype(np.float64)

        per_class_accuracy = np.full(num_classes, np.nan, dtype=np.float64)
        non_empty = class_counts > 0
        per_class_accuracy[non_empty] = correct[non_empty] / class_counts[non_empty]

        logs = logs or {}
        for idx, acc in enumerate(per_class_accuracy):
            logs[f'accuracy_class_{idx}'] = acc

        empty_idxs = np.where(~non_empty)[0]
        if empty_idxs.size:
            print(
                f"Epoch {epoch + 1}: Per-Class Accuracy "
                f"(NaN for empty val classes {empty_idxs.tolist()}): {per_class_accuracy}"
            )
        else:
            print(f"Epoch {epoch + 1}: Per-Class Accuracy: {per_class_accuracy}")

class RichProgressCallback(tf.keras.callbacks.Callback):
    def __init__(self, epochs, steps_per_epoch, validation_steps=0):
        super().__init__()
        self.epochs = int(epochs)
        self.steps_per_epoch = int(steps_per_epoch)
        self.validation_steps = int(validation_steps or 0)

    def on_train_begin(self, logs=None):
        self.progress = Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            refresh_per_second=10,
        )
        self.progress.start()
        self.epoch_task = self.progress.add_task("Epochs", total=self.epochs)

    def on_epoch_begin(self, epoch, logs=None):
        # Training batches for this epoch
        self.train_task = self.progress.add_task(
            f"Train (epoch {epoch+1}/{self.epochs})",
            total=self.steps_per_epoch
        )

    def on_train_batch_end(self, batch, logs=None):
        self.progress.advance(self.train_task, 1)

    def on_test_begin(self, logs=None):
        if self.validation_steps > 0:
            self.val_task = self.progress.add_task("Val", total=self.validation_steps)

    def on_test_batch_end(self, batch, logs=None):
        if hasattr(self, "val_task"):
            self.progress.advance(self.val_task, 1)

    def on_epoch_end(self, epoch, logs=None):
        # Clean up tasks for this epoch
        if hasattr(self, "train_task"):
            self.progress.remove_task(self.train_task)
        if hasattr(self, "val_task"):
            self.progress.remove_task(self.val_task)
            delattr(self, "val_task")

        self.progress.advance(self.epoch_task, 1)

        # Optional: print a neat metrics line under the bars
        if logs:
            metrics = ", ".join(f"{k}={v:.4f}" for k, v in logs.items() if isinstance(v, (int, float)))
            if metrics:
                self.progress.console.print(f"[bold]Epoch {epoch+1}[/bold]: {metrics}")

    def on_train_end(self, logs=None):
        self.progress.stop()
# -----------------------------
# Determine number of classes
# -----------------------------
num_classes = len(next(os.walk(args.train_dir))[1])

# Start Timer
tic = timeit.default_timer()

if args.test_dir:
    # Data Augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        shear_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2]
    )
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Load Training and Test Data (seeded)
    training_set = train_datagen.flow_from_directory(
        args.train_dir,
        target_size=(224, 224),
        batch_size=128,
        class_mode='categorical',
        shuffle=True,
        seed=args.seed
    )
    test_set = test_datagen.flow_from_directory(
        args.test_dir,
        target_size=(224, 224),
        batch_size=128,
        class_mode='categorical',
        shuffle=False,          # usually best for eval consistency
        seed=args.seed
    )
else:
    # Data Augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        shear_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        validation_split=args.val_split  # e.g. 0.2
    )
    training_set = train_datagen.flow_from_directory(
    args.train_dir,
    target_size=(224, 224),
    batch_size=128,
    class_mode='categorical',
    shuffle=True,
    subset='training',
    seed=args.seed
    )
    test_set = train_datagen.flow_from_directory(
    args.train_dir,
    target_size=(224, 224),
    batch_size=128,
    class_mode='categorical',
    shuffle=False,
    subset='validation',
    seed=args.seed
    )

# Steps per epoch
steps_per_epoch = max(training_set.samples // training_set.batch_size, 1)
validation_steps = max(test_set.samples // test_set.batch_size, 1)

# -----------------------------
# Build model from config
# -----------------------------
cfg = MODEL_CONFIG[args.model]

base_model = cfg["backbone_ctor"](
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3)
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)

mlp_units = cfg["head"]["mlp_units"]
wd = cfg["head"]["weight_decay"]

for units in mlp_units:
    if wd is None:
        x = Dense(units, activation="relu")(x)
    else:
        x = Dense(units, activation="relu", kernel_regularizer=l2(wd))(x)

outputs = Dense(num_classes, activation="softmax")(x)
model = Model(inputs=base_model.input, outputs=outputs)

# print(model.summary())
model.save_weights("tmpi.weights.h5")

# -----------------------------
# LR / optimizer from config
# -----------------------------
callbacks_list = []

backup_dir = str(paths["run_dir"] / "backup_restore")
callbacks_list.append(BackupAndRestore(backup_dir=backup_dir))

callbacks_cfg = cfg.get("callbacks", {})
es_cfg = callbacks_cfg.get("early_stopping")
monitor_metric = (es_cfg.get("monitor") if es_cfg else "val_accuracy")
monitor_mode   = (es_cfg.get("mode") if es_cfg else "max")

checkpoint = ModelCheckpoint(
    model_save_path_interim,
    monitor=monitor_metric,
    verbose=2,
    save_best_only=True,
    mode=monitor_mode
)
callbacks_list.append(checkpoint)

callbacks_cfg = cfg.get("callbacks", {})
es_cfg = callbacks_cfg.get("early_stopping")

if es_cfg:
    callbacks_list.append(
        EarlyStopping(
            monitor=es_cfg.get("monitor", "val_accuracy"),
            patience=es_cfg.get("patience", 10),
            mode=es_cfg.get("mode", "max"),
            restore_best_weights=es_cfg.get("restore_best_weights", True),
            verbose=1,
        )
    )

lr_schedule_obj = None
if cfg["lr"]["type"] == "exp":
    lr_schedule_obj = ExponentialDecay(
        initial_learning_rate=cfg["lr"]["initial"],
        decay_steps=cfg["lr"]["steps"],
        decay_rate=cfg["lr"]["rate"],
        staircase=cfg["lr"]["staircase"]
    )
elif cfg["lr"]["type"] == "piecewise":
    def scheduler(epoch):
        return {0: 0.0001, 5: 0.0001, 10: 0.0001, 20: 0.00005, 30: 0.00001, 35: 0.000005}.get(epoch, 0.000001)
    callbacks_list.append(LearningRateScheduler(scheduler, verbose=2))
elif cfg["lr"]["type"] == "constant":
    lr_schedule_obj = None  # use a plain float below
else:
    raise ValueError(f"Unknown LR type: {cfg['lr']['type']}")

opt_type = cfg["opt"]["type"]
opt_kwargs = dict(cfg["opt"]["kwargs"])
if lr_schedule_obj is not None:
    opt_kwargs["learning_rate"] = lr_schedule_obj
elif "initial" in cfg["lr"]:
    opt_kwargs["learning_rate"] = cfg["lr"]["initial"]
optimizer = getattr(tf.keras.optimizers, opt_type)(**opt_kwargs)

# -----------------------------
# Robust way to “apply L2 regularization” globally (if you really want it)
# -----------------------------
# This actually rebuilds layers with the regularizer. It avoids the "set attribute after build" no-op.
GLOBAL_L2 = l2(0.0005 / 2)

def apply_global_l2(layer):
    # Clone function: return a new layer config, optionally injecting kernel_regularizer
    config = layer.get_config()
    # Only apply to layers that have a kernel (Dense/Conv/etc). This avoids touching BatchNorm, Dropout, etc.
    if "kernel_regularizer" in config:
        # Don't override if layer already has a regularizer explicitly set (e.g. your head weight_decay)
        if config.get("kernel_regularizer") is None:
            config["kernel_regularizer"] = tf.keras.regularizers.serialize(GLOBAL_L2)
    return layer.__class__.from_config(config)

# If you want the behaviour “like your old block intended”, enable this:
model = clone_model(model, clone_function=apply_global_l2)
model.load_weights("tmpi.weights.h5")  # restore weights after cloning

# Compile
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks
callbacks_list.append(LrLogger())          # now robust
callbacks_list.append(PerClassAccuracy())  # safe per-class metrics
callbacks_list.append(
    RichProgressCallback(
        epochs=cfg["epochs"],
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps
    )
)
# -----------------------------
# Train
# -----------------------------
history = model.fit(
    training_set,
    steps_per_epoch=steps_per_epoch,
    epochs=cfg["epochs"],
    validation_data=test_set,
    validation_steps=validation_steps,
    callbacks=callbacks_list,
    verbose = 0
)

# -----------------------------
# Save outputs
# -----------------------------
class_accuracies = {k: v for k, v in history.history.items() if 'accuracy_class_' in k}
class_accuracy_df = pd.DataFrame(class_accuracies)
dir_path = os.path.dirname(class_accuracy_save_path)
if dir_path:
    os.makedirs(dir_path, exist_ok=True)
class_accuracy_df.to_csv(class_accuracy_save_path)
# print(class_accuracy_df)

hist_df = pd.DataFrame(history.history)
dir_path = os.path.dirname(history_save_path)
if dir_path:
    os.makedirs(dir_path, exist_ok=True)
hist_df.to_csv(history_save_path)

dir_path = os.path.dirname(model_save_path_final)
if dir_path:
    os.makedirs(dir_path, exist_ok=True)
model.save(model_save_path_final)

toc = timeit.default_timer()
print(f"Training completed in {toc - tic:.2f} seconds")
