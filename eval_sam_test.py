import os
import json
import csv
import numpy as np
import cv2


def load_coco(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_imageid_to_filename(coco):
    return {im["id"]: im["file_name"] for im in coco["images"]}


def build_filename_to_polygons(coco):
    id_to_file = build_imageid_to_filename(coco)
    fn_to_polys = {}
    for ann in coco["annotations"]:
        file_name = id_to_file[ann["image_id"]]
        seg = ann.get("segmentation", [])
        if isinstance(seg, list) and len(seg) > 0:
            polys = seg if isinstance(seg[0], list) else [seg]
            fn_to_polys.setdefault(file_name, []).extend(polys)
    return fn_to_polys


def rasterize_mask(h, w, polygons):
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons:
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask  # 0/1


def dice_iou(pred01, gt01):
    pred = pred01.astype(bool)
    gt = gt01.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    dice = (2.0 * inter) / (pred.sum() + gt.sum() + 1e-8)
    iou = inter / (union + 1e-8)
    return float(dice), float(iou)


def main():
    split_dir = os.path.join("data", "test")
    pred_dir = os.path.join("results", "predictions_sam")
    out_csv = os.path.join("results", "metrics_sam_test.csv")
    os.makedirs("results", exist_ok=True)

    coco_path = os.path.join(split_dir, "_annotations.coco.json")
    if not os.path.exists(coco_path):
        raise FileNotFoundError(f"Missing COCO json: {coco_path}")

    coco = load_coco(coco_path)
    fn_to_polys = build_filename_to_polygons(coco)

    rows = []
    dice_list, iou_list = [], []
    missing_pred = 0

    for file_name, polys in fn_to_polys.items():
        img_path = os.path.join(split_dir, file_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(split_dir, os.path.basename(file_name))
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        gt01 = rasterize_mask(h, w, polys)

        base = os.path.splitext(os.path.basename(file_name))[0]
        pred_path = os.path.join(pred_dir, f"{base}_mask.png")
        if not os.path.exists(pred_path):
            missing_pred += 1
            rows.append([file_name, "", "", "MISSING_PRED"])
            continue

        pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        if pred is None:
            rows.append([file_name, "", "", "BAD_PRED_READ"])
            continue

        pred01 = (pred > 127).astype(np.uint8)
        d, j = dice_iou(pred01, gt01)
        dice_list.append(d)
        iou_list.append(j)
        rows.append([file_name, d, j, "OK"])

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        wri = csv.writer(f)
        wri.writerow(["file_name", "dice", "iou", "status"])
        wri.writerows(rows)
        wri.writerow([])
        wri.writerow(["summary", "", "", ""])
        wri.writerow(["num_samples", len(dice_list), "", ""])
        wri.writerow(["missing_pred", missing_pred, "", ""])
        wri.writerow(["mean_dice", np.mean(dice_list) if dice_list else "", "", ""])
        wri.writerow(["mean_iou", np.mean(iou_list) if iou_list else "", "", ""])

    print("Saved:", out_csv)
    if dice_list:
        print("Mean Dice:", float(np.mean(dice_list)))
        print("Mean IoU :", float(np.mean(iou_list)))
    print("Missing preds:", missing_pred)


if __name__ == "__main__":
    main()
