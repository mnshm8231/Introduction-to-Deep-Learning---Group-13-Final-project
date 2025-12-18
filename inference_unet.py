import os
import json
import torch
import argparse
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms.functional as TF

from model_unet import UNet


def overlay_mask(img, mask):
    overlay = img.copy()
    overlay[mask == 255] = [255, 0, 0]  # red overlay
    blended = cv2.addWeighted(img, 0.6, overlay, 0.4, 0)
    return blended


# -----------------------
# GT helpers (minimal)
# -----------------------
def load_coco_polygons(split_dir):
    coco_path = os.path.join(split_dir, "_annotations.coco.json")
    if not os.path.exists(coco_path):
        return None

    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    id_to_file = {im["id"]: im["file_name"] for im in coco["images"]}
    stem_to_polys = {}

    for ann in coco["annotations"]:
        file_name = id_to_file[ann["image_id"]]
        stem = os.path.splitext(os.path.basename(file_name))[0]

        seg = ann.get("segmentation", [])
        if not isinstance(seg, list) or len(seg) == 0:
            continue

        polys = seg if isinstance(seg[0], list) else [seg]
        stem_to_polys.setdefault(stem, []).extend(polys)

    return stem_to_polys


def rasterize_gt_mask(h, w, polygons):
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in polygons:
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask  # 0/255


def process_single_image(model, device, image_path, output_dir, thresh, stem_to_polys=None):
    img = Image.open(image_path).convert("RGB")
    orig_np = np.array(img)
    filename = os.path.splitext(os.path.basename(image_path))[0]

    # ---- Save GT mask if available (NO overlay) ----
    if stem_to_polys is not None and filename in stem_to_polys:
        gt_mask = rasterize_gt_mask(orig_np.shape[0], orig_np.shape[1], stem_to_polys[filename])
        cv2.imwrite(os.path.join(output_dir, f"{filename}_gt.png"), gt_mask)

    # Resize for model input
    img_resized = img.resize((512, 512))
    t = TF.to_tensor(img_resized).unsqueeze(0).to(device)

    # Run model
    with torch.no_grad():
        out = torch.sigmoid(model(t))[0, 0]

    mask = (out > thresh).cpu().numpy().astype(np.uint8) * 255

    # Resize mask back to original resolution
    mask = cv2.resize(mask, (orig_np.shape[1], orig_np.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 127).astype(np.uint8) * 255

    # Save pred mask
    cv2.imwrite(os.path.join(output_dir, f"{filename}_mask.png"), mask)

    # Save overlay
    overlay = overlay_mask(orig_np, mask)
    cv2.imwrite(os.path.join(output_dir, f"{filename}_overlay.png"), overlay[:, :, ::-1])

    print(f"Processed: {filename}")


def infer(input_path, thresh, ckpt):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    output_dir = os.path.join("results", "predictions_unet")
    os.makedirs(output_dir, exist_ok=True)

    # If input is a split folder (data/test), try to load COCO polygons once
    stem_to_polys = load_coco_polygons(input_path) if os.path.isdir(input_path) else None

    if os.path.isdir(input_path):
        for f in os.listdir(input_path):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                full_path = os.path.join(input_path, f)
                process_single_image(model, device, full_path, output_dir, thresh, stem_to_polys)
    else:
        process_single_image(model, device, input_path, output_dir, thresh, None)

    print("All results saved in", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/test", help="path to an image file OR a directory (e.g., data/test)")
    parser.add_argument("--thr", type=float, default=0.35)
    parser.add_argument("--ckpt", type=str, default="results/best_model_optth.pth")
    args = parser.parse_args()

    infer(args.input, args.thr, args.ckpt)
