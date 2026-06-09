"""Training and evaluation helpers."""

import csv
import os
import random
import numpy as np
import torch
from tqdm import tqdm


def set_random_seeds(seed_value=2026, device="cpu"):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != "cpu":
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def evaluate_accuracy(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    return correct / max(total, 1)


def evaluate_loss_and_accuracy(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss.item())
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    avg_loss = total_loss / max(len(data_loader), 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def train_one_model(
    model,
    optimizer,
    criterion,
    train_loader,
    val_loader,
    device,
    epochs_n=20,
    scheduler=None,
    l1_lambda=0.0,
    log_csv_path=None,
    best_model_path=None,
    early_stop_patience=10,
    early_stop_min_delta=0.0,
    grad_clip_norm=None,
):
    model.to(device)
    history = {
        "epoch": [],
        "epoch_train_loss": [],
        "epoch_train_acc": [],
        "epoch_val_loss": [],
        "epoch_val_acc": [],
        "step_losses": [],
    }
    best_val_acc = -1.0
    no_improve_epochs = 0

    if log_csv_path is not None:
        log_dir = os.path.dirname(log_csv_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])

    epoch_pbar = tqdm(range(epochs_n), desc="Epoch", unit="epoch")
    for epoch_idx in epoch_pbar:
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        batch_pbar = tqdm(train_loader, desc=f"Train {epoch_idx + 1}/{epochs_n}", unit="batch", leave=False)
        for x, y in batch_pbar:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if l1_lambda > 0:
                l1_penalty = 0.0
                for p in model.parameters():
                    l1_penalty = l1_penalty + p.abs().sum()
                loss = loss + l1_lambda * l1_penalty
            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            history["step_losses"].append(float(loss.item()))
            running_loss += float(loss.item())
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            batch_pbar.set_postfix(loss=f"{loss.item():.4f}")

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(len(train_loader), 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = evaluate_loss_and_accuracy(model, val_loader, criterion, device)

        history["epoch"].append(epoch_idx + 1)
        history["epoch_train_loss"].append(train_loss)
        history["epoch_train_acc"].append(train_acc)
        history["epoch_val_loss"].append(val_loss)
        history["epoch_val_acc"].append(val_acc)

        if log_csv_path is not None:
            with open(log_csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([epoch_idx + 1, train_loss, val_loss, train_acc, val_acc])

        improved = val_acc > best_val_acc + early_stop_min_delta
        if improved:
            best_val_acc = val_acc
            no_improve_epochs = 0
            if best_model_path is not None:
                ckpt_dir = os.path.dirname(best_model_path)
                if ckpt_dir:
                    os.makedirs(ckpt_dir, exist_ok=True)
                torch.save(
                    {
                        "epoch": epoch_idx + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_acc": val_acc,
                        "train_acc": train_acc,
                    },
                    best_model_path,
                )
        else:
            no_improve_epochs += 1

        epoch_pbar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            train_acc=f"{train_acc:.4f}",
            val_acc=f"{val_acc:.4f}",
            wait=f"{no_improve_epochs}/{early_stop_patience}" if early_stop_patience is not None else "off",
        )

        if early_stop_patience is not None and no_improve_epochs >= early_stop_patience:
            print(f"Early stopping triggered at epoch {epoch_idx + 1}.")
            break

    return history
