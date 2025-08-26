# data/dataset.py
import random, torch
import torchvision.transforms.functional as TF
from torchvision.datasets import VOCDetection
from torch.utils.data import DataLoader, Subset
from typing import Tuple, List
from config import *

# === VOC classes ===
VOC_CLASSES = [
    "aeroplane","bicycle","bird","boat","bottle","bus","car","cat",
    "chair","cow","diningtable","dog","horse","motorbike","person",
    "pottedplant","sheep","sofa","train","tvmonitor"
]

BASE_CLASSES  = VOC_CLASSES[:-4]  # 16 base
NOVEL_CLASSES = VOC_CLASSES[-4:]  # 4 novel

# === Utils ===
def prepare_sample(img, target, allowed_classes=None, do_augment=True):
    # ... (this function remains unchanged)
    objs = target['annotation']['object']
    if not isinstance(objs, list):
        objs = [objs]
    if do_augment and random.random() < 0.5:
        w = img.width
        img = TF.hflip(img)
        for o in objs:
            xmin, xmax = int(o['bndbox']['xmin']), int(o['bndbox']['xmax'])
            o['bndbox']['xmin'] = w - xmax
            o['bndbox']['xmax'] = w - xmin
    if do_augment and random.random() < 0.5:
        img = TF.adjust_brightness(img, random.uniform(0.8, 1.2))
        img = TF.adjust_contrast(img, random.uniform(0.8, 1.2))
        img = TF.adjust_saturation(img, random.uniform(0.8, 1.2))
    img_tensor = TF.to_tensor(img)
    boxes, labels = [], []
    for o in objs:
        cname = o['name']
        if (allowed_classes is not None) and (cname not in allowed_classes):
            continue
        xmin = int(o['bndbox']['xmin'])
        ymin = int(o['bndbox']['ymin'])
        xmax = int(o['bndbox']['xmax'])
        ymax = int(o['bndbox']['ymax'])
        if xmax <= xmin or ymax <= ymin:
            continue
        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(VOC_CLASSES.index(cname) + 1)
    if len(boxes) == 0:
        boxes_t = torch.zeros((0, 4), dtype=torch.float32)
        labels_t = torch.zeros((0,), dtype=torch.int64)
    else:
        boxes_t = torch.tensor(boxes, dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.int64)
    return img_tensor, {"boxes": boxes_t, "labels": labels_t}

def collate_fn(batch):
    return tuple(zip(*batch))

# === CHANGED: Replaced lambdas with a picklable, callable class ===
class VOCSamplePreparer:
    def __init__(self, allowed_classes=None, do_augment=True):
        self.allowed_classes = allowed_classes
        self.do_augment = do_augment

    def __call__(self, img, target):
        return prepare_sample(
            img,
            target,
            allowed_classes=self.allowed_classes,
            do_augment=self.do_augment
        )

# === Dataset builders ===
def _voc_dataset(root, year, image_set, allowed, aug):
    # This now uses the new callable class
    transform = VOCSamplePreparer(allowed_classes=allowed, do_augment=aug)
    return VOCDetection(
        root, year=year, image_set=image_set, download=False,
        transforms=transform
    )

# === CHANGED: Return datasets, not loaders ===
def get_base_datasets():
    """Return train & val datasets for base training."""
    train_root = r"F:\download\VOC 2007\VOCtrainval_06-Nov-2007"
    test_root  = r"F:\download\VOC 2007\VOCtest_06-Nov-2007"

    train_transform = VOCSamplePreparer(allowed_classes=BASE_CLASSES, do_augment=True)
    val_transform = VOCSamplePreparer(allowed_classes=None, do_augment=False)

    train_base_ds = VOCDetection(train_root, year="2007", image_set="trainval",
                                 download=False, transforms=train_transform)
    val_ds_all = VOCDetection(test_root, year="2007", image_set="test",
                              download=False, transforms=val_transform)

    return train_base_ds, val_ds_all

def get_val_dataset_all():
    """Return full val dataset with all classes (no filtering)."""
    val_root = r"F:\download\VOC 2007\VOCtest_06-Nov-2007"
    return _voc_dataset(val_root, "2007", "test", None, False)

def get_loaders(train_ds, val_ds):
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=NUM_WORKERS)
    val_loader   = DataLoader(val_ds, batch_size=1, shuffle=False,
                              collate_fn=collate_fn, num_workers=NUM_WORKERS)
    return train_loader, val_loader

def build_novel_kshot_subset(k=K_SHOT) -> Tuple[Subset, dict]:
    # Correct the root path here
    train_root = r"F:\download\VOC 2007\VOCtrainval_06-Nov-2007"
    novel_full = _voc_dataset(train_root, "2007", "trainval", NOVEL_CLASSES, False)

    class_counts = {c: 0 for c in NOVEL_CLASSES}
    indices: List[int] = []
    for idx in range(len(novel_full)):
        _, tgt = novel_full[idx]
        labels = [VOC_CLASSES[l-1] for l in tgt["labels"].tolist()] if tgt["labels"].numel() else []
        keep = False
        for c in set(labels):
            if c in class_counts and class_counts[c] < k:
                class_counts[c] += labels.count(c)
                keep = True
        if keep:
            indices.append(idx)
        if all(v >= k for v in class_counts.values()):
            break
    return Subset(novel_full, indices), class_counts

# === Example usage ===
if __name__ == "__main__":
    train_ds, val_ds = get_base_datasets()
    # Now get_loaders receives the correct dataset objects
    train_loader, val_loader = get_loaders(train_ds, val_ds)
    print("Train base size:", len(train_ds), "Val size:", len(val_ds))