"""Deep Learning Multi-Layer Perceptron (MLP) classifier built with PyTorch."""

import copy
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit

from .base import BaseClassifier


def _make_activation(name: str) -> nn.Module:
    name_low = name.lower()
    if name_low == "relu":
        return nn.ReLU()
    if name_low == "tanh":
        return nn.Tanh()
    if name_low in ("leaky_relu", "leakyrelu"):
        return nn.LeakyReLU(negative_slope=0.01)
    raise ValueError(f"Unsupported activation: {name}. Use 'relu', 'tanh', or 'leaky_relu'.")


class BeanMLPNet(nn.Module):
    """Configurable feedforward neural network for tabular dry bean classification."""

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dims: Sequence[int] = (128, 64, 32),
        num_classes: int = 7,
        activation: str = "relu",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.num_classes = int(num_classes)
        self.activation_name = activation
        self.dropout_rate = float(dropout)

        layers: List[nn.Module] = []
        prev_dim = self.input_dim
        n_hidden = len(self.hidden_dims)

        for idx, h_dim in enumerate(self.hidden_dims):
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(_make_activation(activation))
            # Match proposed architecture: Dense(128)->Act->Drop->Dense(64)->Act->Drop->Dense(32)->Act->Out(7)
            apply_drop = (self.dropout_rate > 0.0) and (
                n_hidden == 1 or idx < n_hidden - 1
            )
            if apply_drop:
                layers.append(nn.Dropout(p=self.dropout_rate))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, self.num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class BeanMLPClassifier(BaseClassifier):
    """PyTorch MLP wrapper providing fit/predict/predict_proba, Early Stopping, LR Scheduler & Checkpointing."""

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dims: Sequence[int] = (128, 64, 32),
        num_classes: int = 7,
        activation: Literal["relu", "tanh", "leaky_relu"] = "relu",
        dropout: float = 0.2,
        lr: float = 1e-3,
        batch_size: int = 64,
        epochs: int = 100,
        optimizer: Literal["adam", "sgd", "adamw"] = "adam",
        weight_decay: float = 0.0,
        patience: int = 15,
        use_scheduler: bool = True,
        val_fraction: float = 0.15,
        random_state: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.num_classes = int(num_classes)
        self.activation = activation
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.optimizer_name = optimizer
        self.weight_decay = float(weight_decay)
        self.patience = int(patience)
        self.use_scheduler = bool(use_scheduler)
        self.val_fraction = float(val_fraction)
        self.random_state = int(random_state)

        if device is None:
            self.device_str = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device_str = device

        self.model_: Optional[BeanMLPNet] = None
        self.classes_: Optional[np.ndarray] = None
        self.history_: Dict[str, List[float]] = {}
        self.best_epoch_: int = 0
        self.best_val_loss_: float = float("inf")
        self.best_val_macro_f1_: float = 0.0

    def _build_model(self) -> BeanMLPNet:
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
        model = BeanMLPNet(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            num_classes=self.num_classes,
            activation=self.activation,
            dropout=self.dropout,
        )
        return model.to(torch.device(self.device_str))

    def _build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        opt = self.optimizer_name.lower()
        if opt == "adam":
            return torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        if opt == "adamw":
            wd = self.weight_decay if self.weight_decay > 0 else 1e-4
            return torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=wd)
        if opt == "sgd":
            return torch.optim.SGD(
                model.parameters(), lr=self.lr, momentum=0.9, weight_decay=self.weight_decay
            )
        raise ValueError(f"Unsupported optimizer: {self.optimizer_name}")

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        **kwargs: Any,
    ) -> "BeanMLPClassifier":
        """Train MLP with CrossEntropyLoss, Early Stopping, LR Scheduling, and Model Checkpointing."""
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        self.input_dim = X_arr.shape[1]
        self.classes_ = np.unique(y_arr)
        self.num_classes = len(self.classes_)

        # Map labels to contiguous [0, num_classes - 1]
        class_to_idx = {int(c): i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[int(v)] for v in y_arr], dtype=np.int64)

        if X_val is not None and y_val is not None:
            X_tr, y_tr = X_arr, y_idx
            X_va = np.asarray(X_val, dtype=np.float32)
            y_va = np.array([class_to_idx[int(v)] for v in np.asarray(y_val, dtype=np.int64)], dtype=np.int64)
        else:
            sss = StratifiedShuffleSplit(
                n_splits=1, test_size=self.val_fraction, random_state=self.random_state
            )
            tr_i, va_i = next(sss.split(X_arr, y_idx))
            X_tr, y_tr = X_arr[tr_i], y_idx[tr_i]
            X_va, y_va = X_arr[va_i], y_idx[va_i]

        device = torch.device(self.device_str)
        self.model_ = self._build_model()
        criterion = nn.CrossEntropyLoss()
        optimizer = self._build_optimizer(self.model_)
        scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=max(3, self.patience // 3)
            )
            if self.use_scheduler
            else None
        )

        if device.type == "cuda":
            # The training matrix is small for this tabular task. Keeping it in
            # VRAM avoids thousands of tiny host-to-device copies per fit.
            X_tr_t = torch.from_numpy(X_tr).to(device)
            y_tr_t = torch.from_numpy(y_tr).to(device)
            shuffle_generator = torch.Generator(device=device)
            shuffle_generator.manual_seed(self.random_state)
            train_loader = None
        else:
            g = torch.Generator()
            g.manual_seed(self.random_state)
            train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
            train_loader = DataLoader(
                train_ds, batch_size=self.batch_size, shuffle=True, generator=g
            )
            X_tr_t = None
            y_tr_t = None

        X_va_t = torch.from_numpy(X_va).to(device)
        y_va_t = torch.from_numpy(y_va).to(device)

        self.history_ = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "val_macro_f1": [],
            "lr": [],
        }

        best_val_loss = float("inf")
        best_val_f1 = -1.0
        best_state = copy.deepcopy(self.model_.state_dict())
        best_epoch = 0
        no_improve = 0

        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            use_cuda_metrics = device.type == "cuda"
            if use_cuda_metrics:
                # Avoid synchronizing the GPU for every mini-batch just to read
                # scalar training metrics. Transfer the totals once per epoch.
                running_loss = torch.zeros((), dtype=torch.float64, device=device)
                correct = torch.zeros((), dtype=torch.int64, device=device)
            else:
                running_loss = 0.0
                correct = 0
            total = 0

            if device.type == "cuda":
                order = torch.randperm(
                    len(y_tr_t), generator=shuffle_generator, device=device
                )
                batches = (
                    (X_tr_t[batch_indices], y_tr_t[batch_indices])
                    for batch_indices in order.split(self.batch_size)
                )
            else:
                batches = train_loader

            for bx, by in batches:
                if device.type != "cuda":
                    bx = bx.to(device)
                    by = by.to(device)
                optimizer.zero_grad()
                logits = self.model_(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

                bs = by.size(0)
                preds = torch.argmax(logits, dim=1)
                if use_cuda_metrics:
                    running_loss.add_(loss.detach().to(dtype=torch.float64) * bs)
                    correct.add_((preds == by).sum())
                else:
                    running_loss += float(loss.item()) * bs
                    correct += int((preds == by).sum().item())
                total += bs

            if use_cuda_metrics:
                train_loss = float((running_loss / max(1, total)).item())
                train_acc = float(correct.item() / max(1, total))
            else:
                train_loss = running_loss / max(1, total)
                train_acc = correct / max(1, total)

            self.model_.eval()
            with torch.no_grad():
                val_logits = self.model_(X_va_t)
                val_loss = float(criterion(val_logits, y_va_t).item())
                val_preds = torch.argmax(val_logits, dim=1).cpu().numpy()
                val_acc = float(np.mean(val_preds == y_va))
                val_f1 = float(f1_score(y_va, val_preds, average="macro", zero_division=0))

            current_lr = float(optimizer.param_groups[0]["lr"])
            self.history_["train_loss"].append(train_loss)
            self.history_["val_loss"].append(val_loss)
            self.history_["train_acc"].append(train_acc)
            self.history_["val_acc"].append(val_acc)
            self.history_["val_macro_f1"].append(val_f1)
            self.history_["lr"].append(current_lr)

            if scheduler is not None:
                scheduler.step(val_loss)

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_val_f1 = val_f1
                best_epoch = epoch
                best_state = copy.deepcopy(self.model_.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            if no_improve >= self.patience:
                break

        # Restore best checkpoint weights
        self.model_.load_state_dict(best_state)
        self.best_epoch_ = best_epoch
        self.best_val_loss_ = best_val_loss
        self.best_val_macro_f1_ = best_val_f1

        if checkpoint_path is not None:
            self.save(checkpoint_path)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Compute Softmax class probabilities on X."""
        if self.model_ is None or self.classes_ is None:
            raise RuntimeError("MLP model must be fitted before calling predict_proba.")
        device = torch.device(self.device_str)
        self.model_.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        probas_list: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_arr), 1024):
                bx = torch.from_numpy(X_arr[start : start + 1024]).to(device)
                logits = self.model_(bx)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                probas_list.append(probs)
        return np.vstack(probas_list)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for X."""
        assert self.classes_ is not None
        probas = self.predict_proba(X)
        return self.classes_[np.argmax(probas, axis=1)]

    def count_parameters(self) -> int:
        """Return total number of trainable parameters in the neural network."""
        if self.model_ is None:
            tmp = self._build_model()
            return sum(p.numel() for p in tmp.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.model_.parameters() if p.requires_grad)

    def save(self, path: Union[str, Path]) -> Path:
        """Save model checkpoint (weights + metadata) safely via torch.save."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "init_params": {
                "input_dim": self.input_dim,
                "hidden_dims": self.hidden_dims,
                "num_classes": self.num_classes,
                "activation": self.activation,
                "dropout": self.dropout,
                "lr": self.lr,
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "optimizer": self.optimizer_name,
                "weight_decay": self.weight_decay,
                "patience": self.patience,
                "use_scheduler": self.use_scheduler,
                "val_fraction": self.val_fraction,
                "random_state": self.random_state,
            },
            "classes_": self.classes_.tolist() if self.classes_ is not None else None,
            "state_dict": self.model_.state_dict() if self.model_ is not None else None,
            "history_": self.history_,
            "best_epoch_": self.best_epoch_,
            "best_val_loss_": self.best_val_loss_,
            "best_val_macro_f1_": self.best_val_macro_f1_,
        }
        torch.save(payload, p)
        return p

    @classmethod
    def load(cls, path: Union[str, Path], device: Optional[str] = None) -> "BeanMLPClassifier":
        """Load MLP checkpoint from disk."""
        target_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(path, map_location=torch.device(target_dev), weights_only=False)
        obj = cls(**payload["init_params"], device=target_dev)
        obj.classes_ = (
            np.array(payload["classes_"], dtype=np.int64)
            if payload["classes_"] is not None
            else None
        )
        obj.model_ = obj._build_model()
        if payload["state_dict"] is not None:
            obj.model_.load_state_dict(payload["state_dict"])
            obj.model_.eval()
        obj.history_ = payload.get("history_", {})
        obj.best_epoch_ = payload.get("best_epoch_", 0)
        obj.best_val_loss_ = payload.get("best_val_loss_", float("inf"))
        obj.best_val_macro_f1_ = payload.get("best_val_macro_f1_", 0.0)
        return obj
