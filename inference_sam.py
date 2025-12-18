import os
import json
import argparse
import numpy as np
import cv2
from PIL import Image

import torch
from segment_anything import sam_model_registry, SamPredictor


def overlay_mask(img_rgb, mask01):
    """mask01: 0/1"""
    mask255 = (mask01.astype(np.uint8) * 255)
    overlay = img_rgb.copy()
    overlay[mask255 == 255] = [255, 0, 0]
    blended = cv2.addWeighted(img_rgb, 0.6, overlay, 0.4, 0)
    return blended


def load_coco(coco_path):
    with open(coco_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_imageid_to_filename(coco):
    return {im["id"]: im["file_name"] for im in coco["images"]}


def build_filename_to_bbox_and_polys(coco):
    """
    Returns:
      fn_to_bbox: file_name -> bbox [x,y,w,h]  (use first ann if multiple)
      fn_to_polys: file_name -> list of polygons (for GT mask)
    """
    id_to_file = build_imageid_to_filename(coco)
    fn_to_bbox = {}
    fn_to_polys = {}

    for ann in coco["annotations"]:
        file_name = id_to_file[ann["image_id"]]

        # bbox
        if "bbox" in ann and file_name not in fn_to_bbox:
            fn_to_bbox[file_name] = ann["bbox"]  # [x,y,w,h]

        # polygons
        seg = ann.get("segmentation", [])
        if isinstance(seg, list) and len(seg) > 0:
            polys = seg if isinstance(seg[0], list) else [seg]
            fn_to_polys.setdefault(file_name, []).extend(polys)

    return fn_to_bbox, fn_to_polys


def rasterize_gt_mask(h, w, polygons):
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons:
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask  # 0/255


def process_one(predictor, img_path, bbox_xywh, polygons, out_dir):
    img_pil = Image.open(img_path).convert("RGB")
    img_rgb = np.array(img_pil)  # RGB
    h, w = img_rgb.shape[:2]
    base = os.path.splitext(os.path.basename(img_path))[0]

    # ---- GT mask (no overlay) ----
    if polygons is not None and len(polygons) > 0:
        gt_mask = rasterize_gt_mask(h, w, polygons)
        cv2.imwrite(os.path.join(out_dir, f"{base}_gt.png"), gt_mask)

    # ---- SAM prediction with BOX prompt ----
    x, y, bw, bh = bbox_xywh
    x1, y1 = float(x), float(y)
    x2, y2 = float(x + bw), float(y + bh)
    box_xyxy = np.array([x1, y1, x2, y2], dtype=np.float32)

    predictor.set_image(img_rgb)  # RGB

    # SAM expects box in original image coords; predictor will transform internally
    masks, scores, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=box_xyxy[None, :],
        multimask_output=True
    )

    # pick best mask by score
    best_idx = int(np.argmax(scores))
    best_mask = masks[best_idx].astype(np.uint8)  # 0/1

    # save mask
    cv2.imwrite(os.path.join(out_dir, f"{base}_mask.png"), best_mask * 255)

    # save overlay
    overlay = overlay_mask(img_rgb, best_mask)
    cv2.imwrite(os.path.join(out_dir, f"{base}_overlay.png"), overlay[:, :, ::-1])  # RGB->BGR

    print(f"Processed: {base}  score={float(scores[best_idx]):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument("--model_type", default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    parser.add_argument("--ckpt", default="checkpoints/sam_vit_b_01ec64.pth", help="path to SAM checkpoint")
    args = parser.parse_args()

    split_dir = os.path.join("data", args.split)
    coco_path = os.path.join(split_dir, "_annotations.coco.json")
    if not os.path.exists(coco_path):
        raise FileNotFoundError(f"Missing COCO json: {coco_path}")

    out_dir = os.path.join("results", "predictions_sam")
    os.makedirs(out_dir, exist_ok=True)

    coco = load_coco(coco_path)
    fn_to_bbox, fn_to_polys = build_filename_to_bbox_and_polys(coco)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[args.model_type](checkpoint=args.ckpt)
    sam.to(device=device)
    predictor = SamPredictor(sam)

    for file_name, bbox in fn_to_bbox.items():
        img_path = os.path.join(split_dir, file_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(split_dir, os.path.basename(file_name))
        if not os.path.exists(img_path):
            print("Missing image:", file_name)
            continue

        polys = fn_to_polys.get(file_name, [])
        process_one(predictor, img_path, bbox, polys, out_dir)

    print("All results saved in", out_dir)


if __name__ == "__main__":
    main()
