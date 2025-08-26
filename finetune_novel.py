# finetune_novel.py
import torch
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from config import *
from data.dataset import build_novel_kshot_subset, get_val_dataset_all, get_loaders
from utils.transforms import collate_fn
from torch.utils.data import DataLoader
from models.faster_rcnn import build_model, load_state_dict_loose, only_roi_heads_trainable

def main():
    novel_subset, counts = build_novel_kshot_subset(K_SHOT)
    print("K-shot counts:", counts)
    novel_loader = DataLoader(novel_subset, batch_size=1, shuffle=True, collate_fn=collate_fn, num_workers=NUM_WORKERS)

    model = build_model(num_classes=len(VOC_CLASSES)+1, pretrained=False).to(DEVICE)
    load_state_dict_loose(model, "checkpoints/fasterrcnn_base.pth", device="cpu")
    only_roi_heads_trainable(model)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR_FT, weight_decay=WD)
    scaler = GradScaler()

    for epoch in range(1, FT_EPOCHS + 1):
        model.train()
        running, n = 0.0, 0
        pbar = tqdm(novel_loader, desc=f"[FT Novel] {epoch}/{FT_EPOCHS}")
        for imgs, tgts in pbar:
            imgs = [im.to(DEVICE) for im in imgs]
            tgts = [{k: v.to(DEVICE) for k, v in t.items()} for t in tgts]
            opt.zero_grad()
            with autocast():
                loss = sum(model(imgs, tgts).values())
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            running += loss.item(); n += 1
            pbar.set_postfix(ft_loss=running/n)
        print(f"FT Epoch {epoch} avg_loss={running/max(1,n):.4f}")

    torch.save(model.state_dict(), "checkpoints/fasterrcnn_ft_novel.pth")

if __name__ == "__main__":
    main()
