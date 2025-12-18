import torch
import numpy as np
from sklearn.metrics import precision_recall_curve, f1_score

def iou_score(pred, target, eps=1e-6):
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return float((intersection + eps) / (union + eps))


def precision_recall_f1(pred, target):
    pred = pred.reshape(-1)
    target = target.reshape(-1)

    pred_np = pred.cpu().numpy().astype(int)
    target_np = target.cpu().numpy().astype(int)

    tp = (pred_np * target_np).sum()
    fp = (pred_np * (1 - target_np)).sum()
    fn = ((1 - pred_np) * target_np).sum()

    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    
    return precision, recall, f1


def pr_curve_points(logits, target):
    """
    logits: probability array (after sigmoid) OR torch tensor
    target: 0/1 mask array OR torch tensor
    Returns precision array, recall array, thresholds array
    """
    # Accept both torch tensor and numpy
    if torch.is_tensor(logits):
        logits = logits.detach().reshape(-1).cpu().numpy()
    else:
        logits = np.asarray(logits).reshape(-1)

    if torch.is_tensor(target):
        target = target.detach().reshape(-1).cpu().numpy()
    else:
        target = np.asarray(target).reshape(-1)

    precision, recall, thresholds = precision_recall_curve(target, logits)
    return precision, recall, thresholds


def dice_coefficient(pred, target, eps=1e-6):
    pred = pred.reshape(-1)
    target = target.reshape(-1)

    inter = (pred * target).sum()
    return float((2 * inter + eps) /
                 (pred.sum() + target.sum() + eps))
