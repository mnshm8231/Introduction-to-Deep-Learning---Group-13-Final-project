import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
import cv2


class BrainTumorDataset(Dataset):
    """
    Loads COCO polygon annotations and converts them into tumor binary masks.
    Only category_id == 2 is treated as tumor.
    """

    def __init__(self, folder, augment=False):
        """
        folder: "data/train" or "data/valid" or "data/test"
        """
        self.folder = folder
        self.img_dir = folder

        json_path = os.path.join(folder, "_annotations.coco.json")
        with open(json_path, "r") as f:
            data = json.load(f)

        self.images = data["images"]
        self.annotations = data["annotations"]

        # Map image_id → list of polygons for category_id == 2
        self.img_to_polygons = {}
        for ann in self.annotations:
            # treat ALL categories as tumor
            if ann["category_id"] not in [0, 1, 2]:
                continue
            img_id = ann["image_id"]
            polys = ann["segmentation"]
            if img_id not in self.img_to_polygons:
                self.img_to_polygons[img_id] = []
            self.img_to_polygons[img_id].extend(polys)

        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        info = self.images[idx]
        img_id = info["id"]
        file_name = info["file_name"]

        img_path = os.path.join(self.img_dir, file_name)
        image = Image.open(img_path).convert("RGB")

        w, h = image.size

        # Create blank mask
        mask = np.zeros((h, w), dtype=np.uint8)

        # Rasterize polygons if available
        if img_id in self.img_to_polygons:
            for poly in self.img_to_polygons[img_id]:
                poly_np = np.array(poly).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [poly_np], 1)

        # Convert to PIL to resize uniformly
        mask = Image.fromarray(mask * 255)

        # Resize
        image = image.resize((512, 512))
        mask = mask.resize((512, 512))

        # Data augmentation
        if self.augment:
            image, mask = self.apply_augment(image, mask)

        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()

        return image, mask

    def apply_augment(self, image, mask):
        """ Safe augmentations for medical images """
        if np.random.rand() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        if np.random.rand() < 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        if np.random.rand() < 0.5:
            angle = np.random.uniform(-15, 15)
            image = TF.rotate(image, angle)
            mask = TF.rotate(mask, angle)

        return image, mask
