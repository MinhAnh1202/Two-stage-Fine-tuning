# evaluate.py
import argparse, torch
from tqdm import tqdm
from config import *
from data.dataset import get_val_dataset_all
from utils.transforms import collate_fn
from torch.utils.data import DataLoader
from models.faster_rcnn import build_model, load_state_dict_loose
from torchmetrics.detection.mean_ap import MeanAveragePrecision

def filter_by_allowed(preds, tgts, allowed):
    from copy import deepcopy
    P, T = [], []
    for p,t in zip(preds, tgts):
        p = {k:v.clone() for k,v in p.items()}
        t = {k:v.clone() for k,v in t.items()}
        if p["labels"].numel():
            keep = [i for i,l in enumerate(p["labels"].cpu().tolist()) if VOC_CLASSES[l-1] in allowed]
            p["boxes"] = p["boxes"][keep]; p["scores"] = p["scores"][keep]; p["labels"] = p["labels"][keep]
        if t["labels"].numel():
            keep = [i for i,l in enumerate(t["labels"].cpu().tolist()) if VOC_CLASSES[l-1] in allowed]
            t["boxes"] = t["boxes"][keep]; t["labels"] = t["labels"][keep]
        P.append(p); T.append(t)
    return P, T

def main(split):
    ds = get_val_dataset_all()
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=NUM_WORKERS)

    model = build_model(num_classes=len(VOC_CLASSES)+1, pretrained=False).to(DEVICE)
    load_state_dict_loose(model, "checkpoints/fasterrcnn_ft_novel.pth", device="cpu")
    model.eval()

    metric = MeanAveragePrecision(iou_type="bbox")  # full COCO-style [0.5:0.95]
    with torch.no_grad():
        pbar = tqdm(loader, desc=f"[Eval {split}]")
        for imgs, tgts in pbar:
            imgs = [im.to(DEVICE) for im in imgs]
            tgts = [{k: v.to(DEVICE) for k, v in t.items()} for t in tgts]
            preds = model(imgs)
            if split == "base":
                preds, tgts = filter_by_allowed(preds, tgts, BASE_CLASSES)
            elif split == "novel":
                preds, tgts = filter_by_allowed(preds, tgts, NOVEL_CLASSES)
            metric.update(preds, tgts)

    res = metric.compute()
    for k,v in res.items():
        print(k, v.cpu().numpy().round(4) if isinstance(v, torch.Tensor) else v)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["base","novel","all"], default="all")
    args = ap.parse_args()
    main(args.split)
