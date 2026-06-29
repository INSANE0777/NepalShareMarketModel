"""Training loop — trains one model per forecast horizon."""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

from model import NEPSEMLP
from dataset import get_dataset
from features import ALL_FEATURE_COLS, HORIZONS, SEQ_LEN

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(epochs=50, batch_size=256, horizons=HORIZONS, lr=0.001, rebuild=False):
    """Train a separate model for each forecast horizon."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X, y_price, y_dir, symbols, fmean, fstd = get_dataset(rebuild=rebuild, horizons=horizons)

    # Split once — same split for all horizons
    n = len(X)
    indices = np.random.RandomState(42).permutation(n)
    train_idx = indices[:int(n * 0.8)]
    val_idx = indices[int(n * 0.8):int(n * 0.9)]
    test_idx = indices[int(n * 0.9):]

    X_t = torch.from_numpy(X)
    results = {}

    for h in horizons:
        print(f"\n{'='*60}")
        print(f"Training {h}-day model")
        print(f"{'='*60}")

        y = torch.from_numpy(y_dir[h])

        train_ds = TensorDataset(X_t[train_idx], y[train_idx])
        val_ds = TensorDataset(X_t[val_idx], y[val_idx])
        test_ds = TensorDataset(X_t[test_idx], y[test_idx])

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, pin_memory=True)

        model = NEPSEMLP(X.shape[2], seq_len=X.shape[1], horizons=[h]).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        criterion = torch.nn.BCELoss()

        best_val = float("inf")
        for epoch in range(epochs):
            model.train()
            losses = []
            for xb, yb in train_loader:
                xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
                optimizer.zero_grad()
                _, dirs = model(xb)
                loss = criterion(dirs[0], yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.item())

            model.eval()
            vlosses = []
            correct = 0
            total = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    _, dirs = model(xb)
                    vlosses.append(criterion(dirs[0], yb).item())
                    preds = (dirs[0] > 0.5).float()
                    correct += (preds == yb).sum().item()
                    total += len(yb)

            avg_train = np.mean(losses)
            avg_val = np.mean(vlosses)
            val_acc = correct / total
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"  Epoch {epoch+1:3d}/{epochs} | Train: {avg_train:.4f} | Val: {avg_val:.4f} | Acc: {val_acc:.1%} | LR: {cur_lr:.6f}")
            scheduler.step(avg_val)

            if avg_val < best_val:
                best_val = avg_val
                torch.save({
                    "model_state": model.state_dict(),
                    "input_size": X.shape[2],
                    "horizon": h,
                    "feature_cols": ALL_FEATURE_COLS,
                    "fmean": fmean,
                    "fstd": fstd,
                    "seq_len": SEQ_LEN,
                }, MODEL_DIR / f"model_{h}d.pt")

        # Test
        model.load_state_dict(torch.load(MODEL_DIR / f"model_{h}d.pt", weights_only=False, map_location=DEVICE)["model_state"])
        model.eval()
        test_loader = DataLoader(test_ds, batch_size=batch_size)
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                _, dirs = model(xb)
                preds = (dirs[0] > 0.5).float()
                correct += (preds == yb).sum().item()
                total += len(yb)
        test_acc = correct / total
        results[h] = test_acc
        print(f"  TEST: {test_acc:.1%}")

    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    for h, acc in results.items():
        print(f"  {h:2d}-day direction accuracy: {acc:.1%}")
    print(f"\nModels saved to {MODEL_DIR}/model_*d.pt")
    return results
