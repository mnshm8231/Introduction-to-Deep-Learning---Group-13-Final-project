# DeepLearning Final Project Group 13

This project explores **zero-shot and prompt-based segmentation** methods for brain tumor MRI images, aiming to reduce the dependency on expensive medical annotations.  
We compare **multimodal zero-shot segmentation (CLIPSeg)** with **weakly prompted segmentation (SAM)**, using a fully supervised **UNet** as a performance reference.

---

## Motivation

Medical image analysis faces several challenges:

- Medical images are difficult to acquire due to privacy regulations
- Pixel-wise annotations are time-consuming and require expert knowledge
- Fully supervised training is impractical when annotations are scarce

---

## Methods

### UNet (Supervised Baseline)
- Fully supervised segmentation model
- Trained using pixel-wise ground-truth masks
- Used only as an upper-bound performance reference

### CLIPSeg
- Multimodal vision–language segmentation model
- Inputs: image + text prompt
- Fully zero-shot (no annotation used during inference)

### SAM (Segment Anything Model)
- Vision-only prompt-based segmentation model
- Inputs: image + bounding box prompt
- Bounding boxes obtained from ground-truth annotations
- Represents a weakly supervised setting
- No task-specific training performed

---

## Dataset & Preparation

- Brain tumor MRI dataset
- COCO-style annotations
- Polygon-based box-level annotations
- Dataset splits:
  - `train`
  - `valid`
  - `test`

> Note: Ground-truth annotations are used only for evaluation and as spatial prompts for SAM.

### Preparation 
1. Download the dataset on kaggle https://www.kaggle.com/datasets/pkdarabi/brain-tumor-image-dataset-semantic-segmentation/data

2. prepare the file structure as this
```
data/
├── train
│   ├── _annotations.coco.json
│   ├── xxx.png
│   └──...
│
├── valid
│   ├── _annotations.coco.json
│   ├── xxx.png
│   └──...
│
└── test
    ├── _annotations.coco.json
    ├── xxx.png
    └──...

```

---
## Model Preparation

### CLIPSeg
- CLIPSeg is loaded automatically via Hugging Face.
- No manual checkpoint download is required.
- `from transformers import CLIPSegProcessor , CLIPSegForImageSegmentation`

### SAM (Segment Anything Model)
- SAM requires downloading a pretrained checkpoint manually.

    1. Download the SAM checkpoint from the official repository: https://github.com/facebookresearch/segment-anything

    2. Download example (ViT-B): `wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

    3. Place the checkpoint file under empty folder `checkpoint`
---

## Experiments

- Zero-shot inference with CLIPSeg using different text prompts
- Box-prompt inference with SAM
- Evaluation metrics:
  - Dice coefficient
  - Intersection over Union (IoU)


---

## Project Structure

```text
FINAL/
├── checkpoints/
│ 
├── curves_unet
│   ├── dice.png
│   ├── f1.png
│   ├── iou.png
│   ├── loss.png
│   ├── pr_curve.png
│   └── precision.png      
│
├── dataset.py     # Dataset loader and preprocessing
│
├── model_unet.py    # UNet architecture definition
│
├── train.py     # Training script for UNet (supervised baseline)
│
├── inference_unet.py     # UNet inference on test set
│
├── inference_clipseg.py    # Zero-shot segmentation using CLIPSeg
│
├── inference_sam.py    # Segmentation using SAM
│
├── eval_unet_test.py
│
├── eval_clipseg_test.py
│
├── eval_sam_test.py
│
├── utils.py   # Metric functions
│
├── testDataLoader.py
│
├── requirements.txt
│
└── README.md
```

---
## Structure Overview

- `dataset.py` : handles data loading and preprocessing

- `train.py` : trains a supervised UNet baseline
    - output model weights `results/best_model.pth` & `results/best_model_optth.pth`

    - `best_model.pth` has the best dice coefficient while threshold=0.5

    - `best_model.pth` has the global best dice coefficient with dynamic threshold
        - dynamic threshold will be store in `results/best_threshold.txt` for inference thres


- `inference_*.py` : perform inference for UNet, CLIPSeg, and SAM， 
    - **Outupts segment result in** `results/predictions_*`

-  `eval_*.py` : evaluate segmentation results using Dice and IoU



---

## Notes

- This project is for academic coursework only.
- No model fine-tuning is performed for CLIPSeg or SAM.
- SAM is evaluated in a **weakly supervised setting** using ground-truth bounding boxes.

---

## Acknowledgements
- dataset: https://www.kaggle.com/datasets/pkdarabi/brain-tumor-image-dataset-semantic-segmentation/data
- CLIPSeg: https://github.com/timojl/clipseg
- Segment Anything Model (SAM): https://github.com/facebookresearch/segment-anything