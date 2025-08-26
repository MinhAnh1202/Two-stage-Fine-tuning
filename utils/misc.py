# utils/misc.py
import torch, random, numpy as np, json, matplotlib.pyplot as plt, os

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def save_checkpoint(model, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)

def plot_history(history, out_png=None):
    plt.figure(figsize=(8,5))
    plt.plot(history['train_loss'], label='train_loss')
    plt.plot(history['val_loss'], label='val_loss')
    plt.legend(); plt.xlabel('epoch'); plt.ylabel('loss'); plt.title('Stage 1 Loss')
    if out_png: plt.savefig(out_png, bbox_inches='tight')
    else: plt.show()

def dump_json(obj, path):
    with open(path, "w") as f: json.dump(obj, f, indent=2)
