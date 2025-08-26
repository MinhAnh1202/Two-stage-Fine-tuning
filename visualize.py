# visualize.py
import random, torch, matplotlib.pyplot as plt
from config import *
from data.dataset import get_val_dataset_all
from models.faster_rcnn import build_model, load_state_dict_loose

NUM_SAMPLES = 5
SCORE_THRESH = 0.5

def main():
    ds = get_val_dataset_all()
    idxs = random.sample(range(len(ds)), k=NUM_SAMPLES)

    model = build_model(num_classes=len(VOC_CLASSES)+1, pretrained=False).to(DEVICE)
    load_state_dict_loose(model, "checkpoints/fasterrcnn_ft_novel.pth", device="cpu")
    model.eval()

    with torch.no_grad():
        for i in idxs:
            img_tensor, target = ds[i]
            out = model([img_tensor.to(DEVICE)])[0]
            keep = out["scores"] > SCORE_THRESH
            boxes, scores, labels = out["boxes"][keep].cpu().numpy(), out["scores"][keep].cpu().numpy(), out["labels"][keep].cpu().numpy()
            gt_boxes = target["boxes"].cpu().numpy()

            img_np = img_tensor.permute(1,2,0).cpu().numpy()
            fig, ax = plt.subplots(1, figsize=(8,6))
            ax.imshow(img_np); ax.axis('off')
            for b,s,l in zip(boxes, scores, labels):
                x1,y1,x2,y2 = b
                cls = VOC_CLASSES[l-1] if 1 <= l <= len(VOC_CLASSES) else str(l)
                ax.add_patch(plt.Rectangle((x1,y1), x2-x1, y2-y1, fill=False, edgecolor='red', linewidth=2))
                ax.text(x1, y1-6, f"{cls}:{s:.2f}", color='red', fontsize=9, backgroundcolor='white')
            for b in gt_boxes:
                x1,y1,x2,y2 = b
                ax.add_patch(plt.Rectangle((x1,y1), x2-x1, y2-y1, fill=False, edgecolor='green', linewidth=2, linestyle='--'))
            plt.show()

if __name__ == "__main__":
    main()
