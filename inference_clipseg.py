import os
import json
import argparse
import numpy as np
import cv2
from PIL import Image

import torch
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation


def overlay_mask(img_rgb, mask255):
    overlay = img_rgb.copy()
    overlay[mask255 == 255] = [255, 0, 0]  # red overlay
    blended = cv2.addWeighted(img_rgb, 0.6, overlay, 0.4, 0)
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


def process_single_image(model, processor, device, image_path, output_dir, prompt, thr, input_size=512, stem_to_polys=None):
    img = Image.open(image_path).convert("RGB")
    orig_np = np.array(img)  # RGB
    filename = os.path.splitext(os.path.basename(image_path))[0]

    # ---- Save GT mask if available (NO overlay) ----
    if stem_to_polys is not None and filename in stem_to_polys:
        gt_mask = rasterize_gt_mask(orig_np.shape[0], orig_np.shape[1], stem_to_polys[filename])
        cv2.imwrite(os.path.join(output_dir, f"{filename}_gt.png"), gt_mask)

    # Resize for model input
    img_resized = img.resize((input_size, input_size))

    # Run CLIPSeg
    inputs = processor(text=[prompt], images=[img_resized], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits  # [1, H, W]
        prob = torch.sigmoid(logits)[0].detach().cpu().numpy()  # float, 0~1

    prob = cv2.resize(prob, (input_size, input_size), interpolation=cv2.INTER_LINEAR)

    # Threshold
    mask = (prob > thr).astype(np.uint8) * 255

    # Resize mask back to original resolution
    mask = cv2.resize(mask, (orig_np.shape[1], orig_np.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 127).astype(np.uint8) * 255

    # Save pred mask (include prompt to avoid overwrite)
    cv2.imwrite(os.path.join(output_dir, f"{filename}_mask.png"), mask)

    overlay = overlay_mask(orig_np, mask)
    cv2.imwrite(os.path.join(output_dir, f"{filename}_overlay.png"), overlay[:, :, ::-1])


    print(f"Processed: {filename} (prompt='{prompt}', thr={thr})")


def infer(input_path, prompt, thr, input_size=512):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
    model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")
    model.to(device).eval()

    output_dir = os.path.join("results", "predictions_clipseg")
    os.makedirs(output_dir, exist_ok=True)

    stem_to_polys = load_coco_polygons(input_path) if os.path.isdir(input_path) else None

    if os.path.isdir(input_path):
        for f in os.listdir(input_path):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                full_path = os.path.join(input_path, f)
                process_single_image(model, processor, device, full_path, output_dir, prompt, thr,
                                     input_size=input_size, stem_to_polys=stem_to_polys)
    else:
        process_single_image(model, processor, device, input_path, output_dir, prompt, thr,
                             input_size=input_size, stem_to_polys=None)

    print("All results saved in", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/test", help="path to an image file OR a directory (e.g., data/test)")
    parser.add_argument("--prompt", type=str, default="abnormal area in brain MRI")
    parser.add_argument("--thr", type=float, default=0.05)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()

    infer(args.input, args.prompt, args.thr, input_size=args.size)
