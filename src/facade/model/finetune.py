"""Fine-tuning the last blocks of a pretrained CNN on CPU, with cross-validation by building."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
from PIL import ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import get_model

from facade.model.train import building_weights


class PartlyFrozen(nn.Module):
    """CNN with `features`, `avgpool` and `classifier` (MobileNet, EfficientNet) where only the
    last `trainable_blocks` feature blocks and the classifier are trained."""

    def __init__(self, model: nn.Module, trainable_blocks: int, n_classes: int):
        super().__init__()
        if not 0 < trainable_blocks <= len(model.features):
            raise ValueError(f"trainable_blocks must be 1 to {len(model.features)}")
        self.frozen = model.features[:-trainable_blocks]
        self.trainable = model.features[-trainable_blocks:]
        self.pool = model.avgpool
        self.head = model.classifier
        last = max(i for i, m in enumerate(self.head) if isinstance(m, nn.Linear))
        self.head[last] = nn.Linear(self.head[last].in_features, n_classes)
        for p in self.frozen.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.frozen.eval()                       # frozen batch norm keeps its ImageNet statistics
        return self

    def forward(self, x):
        with torch.no_grad():
            x = self.frozen(x)
        x = self.trainable(x)
        return self.head(torch.flatten(self.pool(x), 1))


def build_finetune_model(arch: str, weights: str | None, trainable_blocks: int,
                         n_classes: int) -> PartlyFrozen:
    """Pretrained torchvision model with a new output layer and all but the last blocks frozen."""
    return PartlyFrozen(get_model(arch, weights=weights), trainable_blocks, n_classes)


def preload(ids, load_image: Callable, resize: int, interpolation: str = "bilinear") -> dict:
    """Images resized once (shorter side) and kept in memory, keyed by image id."""
    r = transforms.Resize(resize, interpolation=transforms.InterpolationMode[interpolation.upper()],
                          antialias=True)
    return {str(i): r(load_image(str(i))) for i in ids}


def make_transforms(resize: int, crop: int, mean, std, interpolation: str = "bilinear",
                    scale=(0.7, 1.0), jitter: float = 0.2):
    """Training transform with augmentation and test transform (centre crop), for preloaded images."""
    mode = transforms.InterpolationMode[interpolation.upper()]
    norm = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    train = transforms.Compose([transforms.CenterCrop(resize),
                                transforms.RandomResizedCrop(crop, scale=tuple(scale), interpolation=mode,
                                                             antialias=True),
                                transforms.RandomHorizontalFlip(),
                                transforms.ColorJitter(jitter, jitter, jitter)] + norm)
    test = transforms.Compose([transforms.CenterCrop(crop)] + norm)
    return train, test


class ImageSet(Dataset):
    def __init__(self, images: list, labels, transform):
        self.images, self.labels, self.transform = images, np.asarray(labels), transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, k):
        return self.transform(self.images[k]), int(self.labels[k])


def train_fold(model: PartlyFrozen, images: list, labels, weights, transform, epochs: int,
               lr_backbone: float, lr_head: float, weight_decay: float, batch_size: int,
               seed: int, log: Callable | None = None) -> list[dict]:
    """Train with building-balanced sampling, AdamW and cosine decay. Returns loss per epoch."""
    torch.manual_seed(seed)
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), len(labels),
                                    replacement=True, generator=torch.Generator().manual_seed(seed))
    loader = DataLoader(ImageSet(images, labels, transform), batch_size=batch_size,
                        sampler=sampler, drop_last=len(labels) > batch_size)
    opt = torch.optim.AdamW([{"params": model.trainable.parameters(), "lr": lr_backbone},
                             {"params": model.head.parameters(), "lr": lr_head}],
                            weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        start, total, n = time.perf_counter(), 0.0, 0
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        schedule.step()
        history.append({"epoch": epoch, "loss": total / max(n, 1),
                        "seconds": round(time.perf_counter() - start, 1)})
        if log:
            log(f"  epoch {epoch}: loss {history[-1]['loss']:.3f}, {history[-1]['seconds']} s")
    return history


@torch.no_grad()
def predict_proba(model: nn.Module, images: list, transform, batch_size: int = 64,
                  flip: bool = True) -> np.ndarray:
    """Class probabilities, averaged over the image and its mirror if `flip`."""
    model.eval()
    out = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        p = model(torch.stack([transform(im) for im in batch])).softmax(1)
        if flip:
            mirrored = torch.stack([transform(ImageOps.mirror(im)) for im in batch])
            p = (p + model(mirrored).softmax(1)) / 2
        out.append(p.numpy())
    return np.concatenate(out)


def cross_validate_finetune(images: dict, ids, y, groups, folds, settings: dict,
                            build_model: Callable[[int], PartlyFrozen], transforms_pair,
                            only_folds=None, log: Callable | None = print):
    """Out-of-fold probabilities from a model fine-tuned on the other folds, for each fold.

    Folds not in `only_folds` are skipped and left as NaN. Returns probabilities, class
    order and the loss history per fold and epoch.
    """
    ids, y, groups, folds = (np.asarray(a) for a in (ids, y, groups, folds))
    ids = ids.astype(str)
    train_tf, test_tf = transforms_pair
    classes = np.unique(y)
    y_idx = np.searchsorted(classes, y)
    proba = np.full((len(y), len(classes)), np.nan)
    history = []
    for f in np.unique(folds):
        if only_folds is not None and f not in only_folds:
            continue
        if log:
            log(f"fold {f}")
        train, test = folds != f, folds == f
        model = build_model(len(classes))
        h = train_fold(model, [images[i] for i in ids[train]], y_idx[train],
                       building_weights(y[train], groups[train]), train_tf,
                       settings["epochs"], settings["lr_backbone"], settings["lr_head"],
                       settings["weight_decay"], settings["batch_size"],
                       settings["seed"] + int(f), log)
        history += [{"fold": int(f), **r} for r in h]
        proba[test] = predict_proba(model, [images[i] for i in ids[test]], test_tf)
    return proba, classes, history
