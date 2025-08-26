# utils/transforms.py
import random, torch, torchvision.transforms.functional as TF
from typing import List, Optional

def prepare_sample(img, target, voc_classes: List[str], allowed_classes: Optional[List[str]]=None, do_augment=True):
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
        xmin = int(o['bndbox']['xmin']); ymin = int(o['bndbox']['ymin'])
        xmax = int(o['bndbox']['xmax']); ymax = int(o['bndbox']['ymax'])
        if xmax <= xmin or ymax <= ymin:
            continue
        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(voc_classes.index(cname) + 1)

    if len(boxes) == 0:
        boxes_t = torch.zeros((0, 4), dtype=torch.float32)
        labels_t = torch.zeros((0,), dtype=torch.int64)
    else:
        boxes_t = torch.tensor(boxes, dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.int64)

    return img_tensor, {"boxes": boxes_t, "labels": labels_t}

def collate_fn(batch):
    return tuple(zip(*batch))
