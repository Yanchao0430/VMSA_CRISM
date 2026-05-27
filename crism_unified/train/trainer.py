import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
from crism_unified.utils.metrics import compute_metrics

class WarmupCosine:
    def __init__(self, optimizer, total_epochs, warmup_epochs=5, min_lr=1e-6, base_lr=3e-4):
        self.optimizer = optimizer
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.min_lr = min_lr
        self.base_lr = base_lr
    def step(self, epoch_idx):
        if epoch_idx < self.warmup_epochs:
            lr = self.base_lr * float(epoch_idx + 1) / float(max(1, self.warmup_epochs))
        else:
            t = (epoch_idx - self.warmup_epochs) / float(max(1, self.total_epochs - self.warmup_epochs))
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + np.cos(np.pi * t))
        for g in self.optimizer.param_groups:
            g["lr"] = float(lr)

def build_class_weights(y, num_classes, max_weight=5.0):
    y = np.asarray(y).astype(int)
    present = np.unique(y)
    w = np.ones(num_classes, dtype=np.float32)
    wp = compute_class_weight(class_weight="balanced", classes=present, y=y).astype(np.float32)
    wp = np.clip(wp, 1.0, max_weight)
    w[present] = wp
    return w

def train_model(model, train_loader, val_loader, cfg_train, loss_cfg, device, y_train=None, num_classes=None):
    epochs = int(cfg_train["epochs"])
    lr = float(cfg_train["lr"])
    wd = float(cfg_train.get("weight_decay", 0.01))
    patience = int(cfg_train.get("early_stopping_patience", 12))
    grad_clip = float(cfg_train.get("grad_clip", 5.0))
    warmup_epochs = int(cfg_train.get("warmup_epochs", 5))
    min_lr = float(cfg_train.get("min_lr", 1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = WarmupCosine(optimizer, epochs, warmup_epochs, min_lr, lr)
    if loss_cfg.get("use_class_weights", True) and y_train is not None and num_classes is not None:
        cw = build_class_weights(y_train, num_classes, float(loss_cfg.get("max_class_weight", 5.0)))
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(cw, dtype=torch.float32, device=device),
            label_smoothing=float(loss_cfg.get("label_smoothing", 0.03))
        )
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=float(loss_cfg.get("label_smoothing", 0.03)))
    best = {"OA": -1.0, "state_dict": None, "metrics": None, "epoch": -1}
    bad_epochs = 0
    for ep in range(epochs):
        scheduler.step(ep)
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * bx.size(0)
        model.eval()
        yt, yp = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device)
                pred = torch.argmax(model(bx), dim=1).cpu().numpy()
                yp.append(pred); yt.append(by.numpy())
        yt = np.concatenate(yt) if yt else np.array([], dtype=int)
        yp = np.concatenate(yp) if yp else np.array([], dtype=int)
        m = compute_metrics(yt, yp) if yt.size else {"OA":0.0,"AA":0.0,"F1":0.0,"kappa":0.0}
        if m["OA"] > best["OA"]:
            best["OA"] = m["OA"]
            best["state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best["metrics"] = m
            best["epoch"] = ep + 1
            bad_epochs = 0
        else:
            bad_epochs += 1
        avg_loss = total_loss / max(1, len(train_loader.dataset))
        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {ep+1:03d}/{epochs} loss={avg_loss:.4f} lr={cur_lr:.6f} OA={m['OA']:.2f} AA={m['AA']:.2f} F1={m['F1']:.2f} kappa={m['kappa']:.2f} time={time.time()-t0:.1f}s")
        if bad_epochs >= patience:
            print(f"[Early Stopping] stop at epoch {ep+1}, best epoch={best['epoch']}, best OA={best['OA']:.2f}")
            break
    if best["state_dict"] is not None:
        model.load_state_dict(best["state_dict"], strict=True)
    return best
