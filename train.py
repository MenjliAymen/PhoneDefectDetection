"""Train the scratch segmentation U-Net.

Example:
    python train.py --epochs 60 --size 384
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from phone_defect.data import load_dataset
from phone_defect.model import build_unet, compile_model


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", default="Images/image", help="folder with phone photos")
    p.add_argument("--masks", default="Images/mask", help="folder with yellow-stroke masks (same file names)")
    p.add_argument("--size", type=int, default=384, help="square training resolution (multiple of 16)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base-filters", type=int, default=16)
    p.add_argument("--val-split", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="models/scratch_unet.keras")
    p.add_argument("--cache", default="cache/dataset_{size}.npz", help="preprocessed dataset cache")
    return p.parse_args()


def augment(img, mask):
    if tf.random.uniform(()) > 0.5:
        img, mask = tf.image.flip_left_right(img), tf.image.flip_left_right(mask)
    if tf.random.uniform(()) > 0.5:
        img, mask = tf.image.flip_up_down(img), tf.image.flip_up_down(mask)
    img = tf.image.random_brightness(img, 0.15)
    img = tf.image.random_contrast(img, 0.8, 1.25)
    return tf.clip_by_value(img, 0.0, 1.0), mask


def make_dataset(X, Y, batch_size, training):
    ds = tf.data.Dataset.from_tensor_slices((X, Y))
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, tf.cast(y, tf.float32)))
    if training:
        ds = ds.shuffle(len(X)).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def save_history_plot(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in zip(axes, ["loss", "dice_coef", "iou"], ["Loss (BCE + Dice)", "Dice", "IoU"]):
        ax.plot(history[key], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def image_level_report(model, X_val, Y_val, threshold=0.5, min_pixels=15):
    """How often the model gets 'is this screen scratched?' right."""
    probs = model.predict(X_val.astype(np.float32) / 255.0, verbose=0)
    pred = (probs > threshold).reshape(len(X_val), -1).sum(axis=1) >= min_pixels
    true = Y_val.reshape(len(Y_val), -1).sum(axis=1) > 0
    tp, tn = int((pred & true).sum()), int((~pred & ~true).sum())
    fp, fn = int((pred & ~true).sum()), int((~pred & true).sum())
    return {"accuracy": (tp + tn) / len(true), "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def main():
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)
    size = (args.size, args.size)

    print("Loading dataset...")
    X, Y, _ = load_dataset(args.images, args.masks, size, args.cache.format(size=args.size))
    has_defect = Y.reshape(len(Y), -1).max(axis=1)
    print(f"{len(X)} images ({int(has_defect.sum())} with scratches), "
          f"scratch pixels: {Y.mean() * 100:.2f}%")

    X_tr, X_val, Y_tr, Y_val = train_test_split(
        X, Y, test_size=args.val_split, random_state=args.seed, stratify=has_defect)

    model = compile_model(build_unet((args.size, args.size, 3), args.base_filters), args.lr)
    print(f"Model parameters: {model.count_params():,}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(out), monitor="val_dice_coef", mode="max", save_best_only=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_dice_coef", mode="max", factor=0.5, patience=5, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_dice_coef", mode="max", patience=12, restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(str(out.with_suffix(".history.csv"))),
    ]
    history = model.fit(
        make_dataset(X_tr, Y_tr, args.batch_size, training=True),
        validation_data=make_dataset(X_val, Y_val, args.batch_size, training=False),
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )

    val = model.evaluate(make_dataset(X_val, Y_val, args.batch_size, False), verbose=0, return_dict=True)
    report = {
        "validation_pixel_metrics": {k: round(float(v), 4) for k, v in val.items()},
        "validation_image_level": image_level_report(model, X_val, Y_val),
        "train_images": len(X_tr),
        "val_images": len(X_val),
        "input_size": args.size,
        "epochs_run": len(history.history["loss"]),
    }
    out.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2))
    save_history_plot(history.history, out.with_suffix(".history.png"))
    print(json.dumps(report, indent=2))
    print(f"Saved best model to {out}")


if __name__ == "__main__":
    main()
