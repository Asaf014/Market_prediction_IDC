import math
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

# ============================== Configuration ==============================
DATA_PATH = r"data/processed/master_dataset.parquet"
TARGET = "future_return_1d"
DATE_COL = "date"
DROP_COLS = {"date", "symbol", "sector", "industry", "sma_50", "usdinr"}
DROP_PREFIXES = ("future_",)

TRAIN_SPLIT = 0.8      
TRAIN_FRACTION = 1.0   

N_COMPONENTS = 2048    
C = 1.0                
EPSILON = 0.01        
GAMMA = None           

EPOCHS = 5
BATCH_SIZE = 8192
LR = 1e-3
SEED = 42
GPU_MEMORY_FRACTION = 0.5   
CHUNK_ROWS = 200_000        
# ===========================================================================


def load_data(path):
    """Read only the needed columns, drop rows without a target, sort by date."""
    schema = pq.read_schema(path)
    
    meta = schema.pandas_metadata or {}
    index_cols = {c for c in meta.get("index_columns", []) if isinstance(c, str)}
    feature_cols = [
        f.name for f in schema
        if (pa.types.is_integer(f.type) or pa.types.is_floating(f.type))
        and f.name not in DROP_COLS
        and f.name not in index_cols
        and not f.name.startswith("__index_level_")
        and f.name != TARGET
        and not f.name.startswith(DROP_PREFIXES)
    ]
    print(f"Using {len(feature_cols)} numeric feature columns.")

    table = pq.read_table(path, columns=[DATE_COL, TARGET] + feature_cols)
    table = table.filter(pc.is_finite(table[TARGET]))   
    table = table.sort_by([(DATE_COL, "ascending")])

    n = table.num_rows
    X = np.empty((n, len(feature_cols)), dtype=np.float32)
    for j, name in enumerate(tqdm(feature_cols, desc="Loading features", unit="col")):
        col = table[name].cast(pa.float32(), safe=False).fill_null(0.0)
        X[:, j] = col.to_numpy()

    y = table[TARGET].cast(pa.float32()).to_numpy().copy()  
    dates = table[DATE_COL].to_numpy()
    del table

    
    for s in range(0, n, CHUNK_ROWS):
        np.nan_to_num(X[s:s + CHUNK_ROWS], copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    return X, y, dates


def date_safe_split_index(dates, fraction):
    """First row of the date at the `fraction` mark, so one date never lands in both sets."""
    rough = int(len(dates) * fraction)
    return int(np.searchsorted(dates, dates[rough], side="left"))


def standardize_in_place(X, n_train):
    """StandardScaler fitted on the training rows only, applied in place in chunks."""
    total = np.zeros(X.shape[1], dtype=np.float64)
    total_sq = np.zeros(X.shape[1], dtype=np.float64)
    for s in range(0, n_train, CHUNK_ROWS):
        block = X[s:min(s + CHUNK_ROWS, n_train)].astype(np.float64)
        total += block.sum(axis=0)
        total_sq += np.square(block).sum(axis=0)
    mean = total / n_train
    std = np.sqrt(np.maximum(total_sq / n_train - mean ** 2, 0.0))
    std[std < 1e-12] = 1.0   

    mean32, inv_std32 = mean.astype(np.float32), (1.0 / std).astype(np.float32)
    for s in range(0, X.shape[0], CHUNK_ROWS):
        block = X[s:s + CHUNK_ROWS]
        block -= mean32
        block *= inv_std32


class RFFSVR(torch.nn.Module):
    """Approximate RBF-kernel SVR: k(x, x') = exp(-gamma * ||x - x'||^2) via random Fourier features."""

    def __init__(self, n_features, n_components, gamma, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("W", torch.randn(n_features, n_components, generator=g) * math.sqrt(2.0 * gamma))
        self.register_buffer("b", torch.rand(n_components, generator=g) * 2.0 * math.pi)
        self.scale = math.sqrt(2.0 / n_components)
        self.linear = torch.nn.Linear(n_components, 1)
        torch.nn.init.zeros_(self.linear.weight)  
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        z = torch.cos(x @ self.W + self.b) * self.scale
        return self.linear(z).squeeze(-1)


def train(model, X_train, y_train, device):
    n_train = len(X_train)
    Xt, yt = torch.from_numpy(X_train), torch.from_numpy(y_train)

    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info()
        if X_train.nbytes + y_train.nbytes < GPU_MEMORY_FRACTION * free_bytes:
            print("Training set fits in VRAM: copying it to the GPU once.")
            Xt, yt = Xt.to(device), yt.to(device)
        else:
            print("Training set too large for VRAM: streaming batches from RAM.")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    steps_per_epoch = math.ceil(n_train / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.0, 1.0 - s / total_steps))
    reg = 1.0 / (C * n_train)   
    model.train()
    bar = tqdm(total=total_steps, desc="Training", unit="batch")
    for epoch in range(EPOCHS):
        perm = torch.randperm(n_train, device=Xt.device)
        for i in range(steps_per_epoch):
            idx = perm[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
            xb = Xt[idx].to(device, non_blocking=True)
            yb = yt[idx].to(device, non_blocking=True)

            pred = model(xb)
            eps_loss = torch.clamp((pred - yb).abs() - EPSILON, min=0.0).mean()
            loss = eps_loss + 0.5 * reg * model.linear.weight.pow(2).sum()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()

            if i % 50 == 0:
                bar.set_postfix(epoch=f"{epoch + 1}/{EPOCHS}", loss=f"{eps_loss.item():.6f}")
            bar.update(1)
    bar.close()

    del Xt, yt
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def predict(model, X, device):
    model.eval()
    out = np.empty(len(X), dtype=np.float32)
    batch = BATCH_SIZE * 4
    for s in tqdm(range(0, len(X), batch), desc="Predicting", unit="batch"):
        xb = torch.from_numpy(X[s:s + batch]).to(device)
        out[s:s + len(xb)] = model(xb).cpu().numpy()
    return out


def main():
    start = time.time()
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA not available, training on CPU (much slower).")

    print("Loading dataset...")
    X, y, dates = load_data(DATA_PATH)

    split = date_safe_split_index(dates, TRAIN_SPLIT)
    print(f"Chronological split: {split:,} train rows / {len(X) - split:,} test rows "
          f"(test starts at {dates[split]}).")

    print("Scaling features (fitted on training rows only)...")
    standardize_in_place(X, split)

    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    if TRAIN_FRACTION < 1.0:
        rng = np.random.default_rng(SEED)
        keep = np.sort(rng.choice(split, size=int(split * TRAIN_FRACTION), replace=False))
        X_train, y_train = X_train[keep], y_train[keep]
        print(f"Training on a {TRAIN_FRACTION:.0%} subset: {len(X_train):,} rows.")

    gamma = GAMMA if GAMMA is not None else 1.0 / X.shape[1]
    model = RFFSVR(X.shape[1], N_COMPONENTS, gamma, SEED).to(device)

    train(model, X_train, y_train, device)
    y_pred = predict(model, X_test, device)

    y_true = y_test.astype(np.float64)
    err = y_true - y_pred.astype(np.float64)
    mae = np.abs(err).mean()
    rmse = np.sqrt(np.square(err).mean())
    r2 = 1.0 - np.square(err).sum() / np.square(y_true - y_true.mean()).sum()
    naive_mae = np.abs(y_true).mean()  

    print("\n--- Final Model Evaluation ---")
    print(f"Model MAE:  {mae:.6f} (Lower is better)")
    print(f"Naive MAE:  {naive_mae:.6f} (Baseline to beat)")
    print(f"Model RMSE: {rmse:.6f} (Lower is better)")
    print(f"Model R²:   {r2:.6f} (Higher is better)")
    print(f"Total time: {time.time() - start:.1f} s")

    if mae < naive_mae:
        print("\nSUCCESS: The model beat the naive baseline.")
    else:
        print("\nNOTE: The model did not beat the naive baseline.")


if __name__ == "__main__":
    main()
