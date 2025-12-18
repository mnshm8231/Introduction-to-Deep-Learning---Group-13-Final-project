
from dataset import BrainTumorDataset

train_ds = BrainTumorDataset("../data/train", augment=False)
print("Train Dataset size =", len(train_ds))

trian_img, train_mask = train_ds[0]
print("Image shape:", trian_img.shape)
print("Mask shape:", train_mask.shape)
print("Mask unique values:", train_mask.unique())
print("")



valid_ds = BrainTumorDataset("../data/valid", augment=False)
print("Valid Dataset size =", len(valid_ds))

valid_img, valid_mask = valid_ds[0]
print("Image shape:", valid_img.shape)
print("Mask shape:", valid_mask.shape)
print("Mask unique values:", valid_mask.unique())
print("")

test_ds = BrainTumorDataset("../data/test", augment=False)
print("Test Dataset size =", len(test_ds))

test_img, test_mask = test_ds[0]
print("Image shape:", test_img.shape)
print("Mask shape:", test_mask.shape)
print("Mask unique values:", test_mask.unique())
