"""Training the eye-state model on the MRL Eye dataset."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from driverCheck.dataset import (
    DatasetError, augment_batch, load_arrays, scan_samples, split_by_subject,
)
from driverCheck.model import EyeStateNet, LABELS, save_checkpoint


@torch.no_grad()
def evaluate(model, x, y, device, batch_size: int = 512):
    """Return (accuracy, confusion matrix). Rows = true label, cols = predicted."""
    model.eval()
    preds = []
    for start in range(0, len(x), batch_size):
        xb = x[start:start + batch_size].to(device).float() / 255.0
        preds.append(model(xb).argmax(dim=1).cpu())
    pred = torch.cat(preds)
    accuracy = (pred == y).float().mean().item()
    confusion = [[int(((y == t) & (pred == p)).sum()) for p in (0, 1)] for t in (0, 1)]
    return accuracy, confusion


def recalls(confusion):
    """Per-class recall: the share of closed (and of open) eyes classified correctly."""
    return tuple(row[i] / max(sum(row), 1) for i, row in enumerate(confusion))


def format_confusion(confusion) -> str:
    """Plain-language table: what the eye really was vs. what the model said."""
    header = ["", *(f'Model said "{label}"' for label in LABELS)]
    table = [header]
    for label, row in zip(LABELS, confusion):
        total = max(sum(row), 1)
        table.append([f"Eye was really {label}",
                      *(f"{v:,} ({v / total:.1%})" for v in row)])
    widths = [max(len(r[i]) for r in table) for i in range(3)]
    lines = ["  ".join([r[0].ljust(widths[0]), r[1].rjust(widths[1]),
                        r[2].rjust(widths[2])]) for r in table]

    missed, closed_total = confusion[0][1], max(sum(confusion[0]), 1)
    false_alarms, open_total = confusion[1][0], max(sum(confusion[1]), 1)
    lines += [
        "",
        f"Closed eyes missed (called open):   {missed:,} of {closed_total:,} "
        f"({missed / closed_total:.1%})",
        f"False alarms (open called closed):  {false_alarms:,} of {open_total:,} "
        f"({false_alarms / open_total:.1%})",
    ]
    return "\n".join(lines)


def _subsample(samples, limit, rng):
    return samples if limit is None or len(samples) <= limit else rng.sample(samples, limit)


def train_eye_model(
    data_dir: Path, output: Path, epochs: int = 8, batch_size: int = 128,
    lr: float = 1e-3, seed: int = 42, max_images: int | None = None,
) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Training on: {name}")

    samples = scan_samples(data_dir)
    train_s, val_s, test_s = split_by_subject(samples, seed=seed)
    subjects = {k: sorted({s.subject for s in v})
                for k, v in (("train", train_s), ("val", val_s), ("test", test_s))}
    print(f"Found {len(samples)} images from "
          f"{sum(len(v) for v in subjects.values())} subjects "
          f"(train {len(subjects['train'])}, val {len(subjects['val'])}, "
          f"test {len(subjects['test'])}).")

    if max_images:  # quick smoke-test mode
        train_s = _subsample(train_s, max_images, rng)
        val_s = _subsample(val_s, max(max_images // 4, 1), rng)
        test_s = _subsample(test_s, max(max_images // 4, 1), rng)

    print("Loading images...")
    x_train, y_train = load_arrays(train_s)
    x_val, y_val = load_arrays(val_s)
    x_test, y_test = load_arrays(test_s)

    model = EyeStateNet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(x_train)
    steps_per_epoch = math.ceil(n / batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * steps_per_epoch)

    best_bal, best_acc, best_state = -1.0, 0.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            xb = augment_batch(x_train[idx].to(device).float() / 255.0)
            yb = y_train[idx].to(device)
            loss = F.cross_entropy(model(xb), yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(idx)

        val_acc, val_conf = evaluate(model, x_val, y_val, device)
        val_bal = sum(recalls(val_conf)) / 2
        print(f"Epoch {epoch}/{epochs}  loss {total_loss / n:.4f}  "
              f"val accuracy {val_acc:.1%}  balanced {val_bal:.1%}")
        if val_bal > best_bal:
            best_bal, best_acc = val_bal, val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_acc, confusion = evaluate(model, x_test, y_test, device)
    rec_closed, rec_open = recalls(confusion)
    test_bal = (rec_closed + rec_open) / 2
    print(f"\nBest validation: accuracy {best_acc:.1%}, balanced {best_bal:.1%}")
    print(f"Test on unseen subjects: accuracy {test_acc:.1%}, balanced {test_bal:.1%}")
    print(f"Closed eyes correctly detected: {rec_closed:.1%}")
    print(f"Open eyes correctly detected:   {rec_open:.1%}")
    print(f"\nTest results on people the model never saw "
          f"({sum(map(sum, confusion)):,} eye images):")
    print(format_confusion(confusion))

    metrics = {
        "val_accuracy": best_acc, "val_balanced_accuracy": best_bal,
        "test_accuracy": test_acc, "test_balanced_accuracy": test_bal,
        "test_recall_closed": rec_closed, "test_recall_open": rec_open,
        "test_confusion": confusion, "epochs": epochs, "seed": seed,
        "train_images": n, "val_images": len(x_val), "test_images": len(x_test),
        "subjects": subjects,
    }
    model.cpu()
    save_checkpoint(model, output, metrics)
    output.with_suffix(".json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model to {output}")
    return metrics