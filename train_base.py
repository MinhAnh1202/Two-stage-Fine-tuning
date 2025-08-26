# train_base.py
import time, torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from config import *
from data.dataset import get_base_datasets, get_loaders
from models.faster_rcnn import build_model, freeze_backbone
from utils.metrics import evaluate_loss_and_map
from utils.misc import save_checkpoint, plot_history, seed_everything

def main():
    seed_everything(42)
    train_ds, val_ds = get_base_datasets()
    train_loader, val_loader = get_loaders(train_ds, val_ds)

    model = build_model(num_classes=len(VOC_CLASSES)+1, pretrained=True).to(DEVICE)
    freeze_backbone(model, True)  # freeze backbone initially

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR_BASE, weight_decay=WD)
    sched = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    scaler = GradScaler()

    best_val = float("inf")
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'val_map50': []}

    for epoch in range(1, BASE_EPOCHS + 1):
        model.train()
        if epoch == 2:  # unfreeze at epoch 2 like your notebook
            freeze_backbone(model, False)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR_BASE, weight_decay=WD)
            scaler = GradScaler()

        running_loss, n_batches = 0.0, 0
        pbar = tqdm(train_loader, desc=f"[Base Train] {epoch}/{BASE_EPOCHS}")
        for imgs, tgts in pbar:
            imgs = [im.to(DEVICE) for im in imgs]
            tgts = [{k: v.to(DEVICE) for k, v in t.items()} for t in tgts]
            opt.zero_grad()
            with autocast():
                loss_dict = model(imgs, tgts)
                loss = sum(loss_dict.values())
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()

            running_loss += loss.item(); n_batches += 1
            pbar.set_postfix(train_loss=running_loss/n_batches)

        avg_train = running_loss / max(1, n_batches)
        val_loss, val_res, map50 = evaluate_loss_and_map(model, val_loader, DEVICE, iou_thresholds=VAL_IOU_LIST)
        sched.step(val_loss)

        history['train_loss'].append(avg_train)
        history['val_loss'].append(val_loss)
        history['val_map50'].append(map50)

        print(f"Epoch {epoch}: train={avg_train:.4f} val={val_loss:.4f} mAP50={map50:.4f}")

        if val_loss < best_val:
            best_val = val_loss; epochs_no_improve = 0
            save_checkpoint(model, "checkpoints/fasterrcnn_base.pth")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print("Early stopping.")
                break

    plot_history(history, out_png="checkpoints/stage1_loss.png")

if __name__ == "__main__":
    main()
