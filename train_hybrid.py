import os
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import numpy as np

from models_hybrid import RPPGNet
from rppg_dataset import RPPGDataset

DATA_ROOT = r"C:/MyProject/raw/raw"
OUT_DIR = r"C:/MyProject/models"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

SEQ_LEN = 60
BATCH_SIZE = 4
EPOCHS = 50
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = RPPGDataset(DATA_ROOT, seq_len=SEQ_LEN, frame_resize=(128,128), frames_step=1)

if len(dataset) == 0:
    raise RuntimeError("No samples found in dataset. Check DATA_ROOT and preprocessing.")

sample = None
for i in range(len(dataset)):
    s = dataset[i]
    if s is not None:
        sample = s
        break
if sample is None:
    raise RuntimeError("All dataset samples are None. Inspect rppg_dataset internals.")
X0, y0 = sample
print("SANITY CHECK: dataset first sample X0 type/shape:", type(X0), getattr(X0, "shape", None))
print("SANITY CHECK: dataset first sample y0:", y0)

n = len(dataset)
idxs = np.arange(n)
np.random.shuffle(idxs)
split = int(0.8*n)
train_idx, val_idx = idxs[:split], idxs[split:]

train_ds = Subset(dataset, train_idx)
val_ds = Subset(dataset, val_idx)

def safe_collate(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    Xs, ys = zip(*batch)

    X_tensors = []
    for x in Xs:
        if isinstance(x, np.ndarray):
            xt = torch.from_numpy(x)
        else:
            xt = x
        if xt.ndim == 4:
            t0 = xt.shape
            if t0[-1] in (1,3) and t0[1] == 128:
                xt = xt.permute(0, 3, 1, 2).contiguous()
            elif t0[1] in (1,3) and t0[2] == 128:
                pass
            elif t0[0] in (1,3) and t0[1] == SEQ_LEN:
                xt = xt.permute(1,0,2,3).contiguous()
            else:
                pass
        else:
            raise RuntimeError(f"Unexpected sample ndim {xt.ndim} in collate. xt.shape={xt.shape}")
        xt = xt.float() / 255.0
        X_tensors.append(xt)

    X_batch = torch.stack(X_tensors, dim=0)

    y_tensors = []
    for y in ys:
        if isinstance(y, np.ndarray):
            yt = torch.from_numpy(y)
        else:
            yt = y
        yt = yt.float()
        yt = yt.view(-1)
        y_tensors.append(yt)
    y_batch = torch.stack(y_tensors, dim=0).view(-1)

    return X_batch, y_batch

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=safe_collate)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=safe_collate)

model = RPPGNet(spatial_feat=64, shortterm_dim=128, lstm_hidden=128, seq_len=SEQ_LEN).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.MSELoss()

best_val_loss = 1e9
printed_shapes = False

for epoch in range(EPOCHS):
    model.train()
    train_losses = []
    for batch in train_loader:
        if batch is None:
            continue
        X, y = batch
        if X.ndim != 5:
            raise RuntimeError(f"Unexpected X ndim {X.ndim} in training loop. X.shape={X.shape}")

        B, T, C, H, W = X.shape
        if T != SEQ_LEN:
            if T < SEQ_LEN:
                pad_len = SEQ_LEN - T
                pad = torch.zeros(B, pad_len, C, H, W)
                X = torch.cat([X, pad], dim=1)
            else:
                X = X[:, :SEQ_LEN, ...]

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        if not printed_shapes:
            print("TRAIN BATCH SHAPES X,y:", X.shape, y.shape)
            printed_shapes = True

        preds = model(X)
        if preds.dim() == 2 and preds.size(1) == 1:
            preds = preds.squeeze(1)
        elif preds.dim() > 2:
            preds = preds.view(preds.size(0), -1).mean(dim=1)

        y_vec = y.view(-1)
        if preds.shape != y_vec.shape:
            try:
                preds = preds.view_as(y_vec)
            except Exception as e:
                raise RuntimeError(f"Shape mismatch preds {preds.shape} vs y {y_vec.shape}") from e

        loss = criterion(preds, y_vec)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
    model.eval()
    val_losses = []
    with torch.no_grad():
        for batch in val_loader:
            if batch is None:
                continue
            Xv, yv = batch
            if Xv.ndim != 5:
                raise RuntimeError(f"Unexpected Xv ndim {Xv.ndim} in val loop. Xv.shape={Xv.shape}")
            Xv = Xv.to(DEVICE)
            yv = yv.to(DEVICE)
            pv = model(Xv)
            if pv.dim() == 2 and pv.size(1) == 1:
                pv = pv.squeeze(1)
            elif pv.dim() > 2:
                pv = pv.view(pv.size(0), -1).mean(dim=1)
            yv_vec = yv.view(-1)
            if pv.shape != yv_vec.shape:
                try:
                    pv = pv.view_as(yv_vec)
                except:
                    raise RuntimeError(f"Shape mismatch in val pv {pv.shape} vs yv {yv_vec.shape}")
            lv = criterion(pv, yv_vec)
            val_losses.append(lv.item())

    avg_train = np.mean(train_losses) if len(train_losses) else float('nan')
    avg_val = np.mean(val_losses) if len(val_losses) else float('nan')
    print(f"Epoch {epoch:02d} TrainLoss={avg_train:.4f} ValLoss={avg_val:.4f}")

    if avg_val < best_val_loss:
        best_val_loss = avg_val
        torch.save({
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'epoch': epoch
        }, os.path.join(OUT_DIR, "rppgnet_best.pth"))
        print("Saved best model.")

torch.save(model.state_dict(), os.path.join(OUT_DIR, "rppgnet_last.pth"))
print("Training complete.")
