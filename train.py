import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

from dataset import BrainTumorDataset
from model_unet import UNet
from utils import (
    dice_coefficient,
    iou_score,
    precision_recall_f1,
    pr_curve_points
)


def _best_threshold_by_dice(probs_flat: np.ndarray, targets_flat: np.ndarray,
                            thresholds: np.ndarray):
    """
    probs_flat: numpy array, shape [N] in [0,1]
    targets_flat: numpy array, shape [N] values 0/1
    thresholds: numpy array of candidate thresholds

    Returns: best_th, best_dice, (best_precision, best_recall, best_f1)
    """
    eps = 1e-6
    best_th = 0.5
    best_dice = -1.0
    best_metrics = (0.0, 0.0, 0.0)

    # Ensure int 0/1
    t = (targets_flat > 0.5).astype(np.uint8)

    for th in thresholds:
        p = (probs_flat > th).astype(np.uint8)

        tp = (p & t).sum()
        fp = (p & (1 - t)).sum()
        fn = ((1 - p) & t).sum()

        dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)

        if dice > best_dice:
            best_dice = float(dice)
            best_th = float(th)
            best_metrics = (float(precision), float(recall), float(f1))

    return best_th, best_dice, best_metrics


def train():

    # -------------------------
    # Dataset + Dataloader
    # -------------------------
    train_set = BrainTumorDataset("data/train", augment=True)
    val_set   = BrainTumorDataset("data/valid", augment=False)

    train_loader = DataLoader(train_set, batch_size=8, shuffle=True)
    val_loader   = DataLoader(val_set, batch_size=8, shuffle=False)

    # -------------------------
    # Model + Optimizer
    # -------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)

    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=5e-5)

    epochs = 50

    os.makedirs("results/curves", exist_ok=True)

    train_losses = []
    val_dices = []
    val_ious = []
    val_precisions = []
    val_recalls = []
    val_f1s = []

    # --- NEW: track best threshold per epoch (optional to inspect) ---
    val_best_thresholds = []
    val_best_dices_optth = []
    val_best_f1s_optth = []

    # Original best model (based on Dice at threshold=0.5)
    best_dice = 0.0
    best_path = "results/best_model.pth"

    # --- NEW: best model based on best threshold Dice ---
    best_dice_optth = 0.0
    best_path_optth = "results/best_model_optth.pth"
    best_th_path = "results/best_threshold.txt"

    # Candidate thresholds to scan each epoch (you can adjust density)
    th_candidates = np.linspace(0.05, 0.95, 19)  # 0.05, 0.10, ... 0.95

    # ============================================================
    # Training Loop
    # ============================================================
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0

        # -----------------
        # Training
        # -----------------
        for img, mask in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):

            img, mask = img.to(device), mask.to(device)
            opt.zero_grad()

            logits = model(img)
            loss = loss_fn(logits, mask)

            loss.backward()
            opt.step()

            epoch_loss += loss.item()

        train_losses.append(epoch_loss / len(train_loader))

        # -----------------
        # Validation
        # -----------------
        model.eval()
        dices = []
        ious = []
        precisions = []
        recalls = []
        f1s = []

        # For PR curve + NEW threshold search
        all_logits = []
        all_targets = []

        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)

                logits = model(img)            # raw output
                prob = torch.sigmoid(logits)   # probability map

                # Original fixed threshold=0.5 (KEEP)
                pred = (prob > 0.5).float()

                # -------- Metrics @0.5 --------
                dices.append(dice_coefficient(pred, mask))
                ious.append(iou_score(pred, mask))

                precision, recall, f1 = precision_recall_f1(pred, mask)
                precisions.append(precision)
                recalls.append(recall)
                f1s.append(f1)

                # accumulate for PR curve + threshold search
                all_logits.append(prob.detach().cpu().numpy().reshape(-1))
                all_targets.append(mask.detach().cpu().numpy().reshape(-1))

        # Mean metrics per epoch (KEEP)
        val_dice = float(sum(dices) / len(dices))
        val_iou  = float(sum(ious) / len(ious))
        val_precision = float(sum(precisions) / len(precisions))
        val_recall    = float(sum(recalls) / len(recalls))
        val_f1        = float(sum(f1s) / len(f1s))

        val_dices.append(val_dice)
        val_ious.append(val_iou)
        val_precisions.append(val_precision)
        val_recalls.append(val_recall)
        val_f1s.append(val_f1)

        # -------------------------
        # NEW: Find best threshold on validation (per-epoch)
        # -------------------------
        probs_flat = np.concatenate(all_logits)
        targets_flat = np.concatenate(all_targets)

        best_th, best_dice_this_epoch, (best_p, best_r, best_f1_epoch) = _best_threshold_by_dice(
            probs_flat, targets_flat, th_candidates
        )

        val_best_thresholds.append(best_th)
        val_best_dices_optth.append(best_dice_this_epoch)
        val_best_f1s_optth.append(best_f1_epoch)

        # -------------------------
        # Print Epoch Summary (KEEP + ADD)
        # -------------------------
        print(
            f"Epoch {epoch}: "
            f"Loss={train_losses[-1]:.4f}, "
            f"Dice={val_dice:.4f}, IoU={val_iou:.4f}, "
            f"Precision={val_precision:.4f}, Recall={val_recall:.4f}, F1={val_f1:.4f}"
        )
        print(
            f"  [BestTh Scan] BestTh={best_th:.2f}, "
            f"BestDice@Th={best_dice_this_epoch:.4f}, "
            f"P={best_p:.4f}, R={best_r:.4f}, F1={best_f1_epoch:.4f}"
        )

        # -------------------------
        # Save best model (ORIGINAL @0.5) - KEEP
        # -------------------------
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), best_path)
            print("🔥 Best model updated! (threshold=0.5 metric)")

        # -------------------------
        # NEW: Save best model based on best-threshold Dice
        # -------------------------
        if best_dice_this_epoch > best_dice_optth:
            best_dice_optth = best_dice_this_epoch
            torch.save(model.state_dict(), best_path_optth)
            with open(best_th_path, "w", encoding="utf-8") as f:
                f.write(f"{best_th}\n")
            print("🌟 Best opt-threshold model updated!")
            print(f"🌟 Saved best threshold to {best_th_path}")

    # ============================================================
    # After Training — Plot Curves (KEEP)
    # ============================================================

    # Training Loss
    plt.figure()
    plt.plot(train_losses)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig("results/curves/loss.png")
    plt.close()

    # Dice Curve (@0.5)
    plt.figure()
    plt.plot(val_dices)
    plt.title("Validation Dice Coefficient (threshold=0.5)")
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.savefig("results/curves/dice.png")
    plt.close()

    # IoU Curve
    plt.figure()
    plt.plot(val_ious)
    plt.title("Validation IoU (threshold=0.5)")
    plt.xlabel("Epoch")
    plt.ylabel("IoU")
    plt.savefig("results/curves/iou.png")
    plt.close()

    # Precision
    plt.figure()
    plt.plot(val_precisions)
    plt.title("Validation Precision (threshold=0.5)")
    plt.xlabel("Epoch")
    plt.ylabel("Precision")
    plt.savefig("results/curves/precision.png")
    plt.close()

    # Recall
    plt.figure()
    plt.plot(val_recalls)
    plt.title("Validation Recall (threshold=0.5)")
    plt.xlabel("Epoch")
    plt.ylabel("Recall")
    plt.savefig("results/curves/recall.png")
    plt.close()

    # F1
    plt.figure()
    plt.plot(val_f1s)
    plt.title("Validation F1-Score (threshold=0.5)")
    plt.xlabel("Epoch")
    plt.ylabel("F1")
    plt.savefig("results/curves/f1.png")
    plt.close()

    # ============================================================
    # PR Curve (KEEP)
    # ============================================================
    print("Computing PR curve...")

    # NOTE: all_logits/all_targets here come from the LAST epoch validation (same as your original behavior)
    all_logits_np = np.concatenate(all_logits)
    all_targets_np = np.concatenate(all_targets)

    precision, recall, thresholds = pr_curve_points(all_logits_np, all_targets_np)

    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.savefig("results/curves/pr_curve.png")
    plt.close()

    print("Training complete. Metrics and curves saved.")
    print(f"Best @0.5 Dice model: {best_path} (Dice={best_dice:.4f})")
    print(f"Best @opt-th Dice model: {best_path_optth} (Dice@Th={best_dice_optth:.4f}), threshold saved at {best_th_path}")


if __name__ == "__main__":
    train()
