# utils/metrics.py
import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm

def evaluate_loss_and_map(model, val_loader, device, iou_thresholds=[0.5]):
    model.eval()
    val_metric = MeanAveragePrecision(iou_type="bbox", iou_thresholds=iou_thresholds)
    total_loss = 0.0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="[Val]")
        for imgs, tgts in pbar:
            imgs = [im.to(device) for im in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]

            # 1) compute loss (requires train mode)
            model.train()
            loss_dict = model(imgs, tgts)
            batch_loss = sum(l.item() for l in loss_dict.values())
            total_loss += batch_loss

            # 2) predictions for metrics
            model.eval()
            preds = model(imgs)
            val_metric.update(preds, tgts)

    results = val_metric.compute()
    val_loss = total_loss / len(val_loader)
    map50 = results.get('map_50', torch.tensor(0.0)).item() if isinstance(results.get('map_50'), torch.Tensor) else 0.0
    return val_loss, results, map50
