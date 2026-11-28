"""Scene filter with a Places365 classifier (#20, Sun et al. 2025 section S2).

Each image is classified into the 365 Places365 scene categories. The probabilities of
the building-related categories (listed in config.yaml) are summed, and the image is
kept if this building score reaches a threshold. Sun et al. used VGG16, which is only
published for Caffe. We use the ResNet50 released by the Places365 authors for PyTorch.

Torch is imported only inside `Places365Classifier`, so the rest of this module and
its tests run without it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics, as in Places365

def read_categories(path: Path | str) -> list[str]:
    """Category names in model output order, e.g. 'building_facade', 'church/outdoor'.

    The file has lines like '/b/building_facade 68'.
    """
    names = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            label, idx = line.split()
            names[int(idx)] = label[3:]  # drop the '/b/' prefix
    return [names[i] for i in range(len(names))]

def category_indices(categories: list[str], selected: list[str]) -> np.ndarray:
    """Positions of `selected` in `categories`. Raises on unknown names."""
    unknown = sorted(set(selected) - set(categories))
    if unknown:
        raise ValueError(f"Unknown Places365 categories: {unknown}")
    return np.array([categories.index(c) for c in selected])


def summarise(probs: np.ndarray, categories: list[str], building_idx: np.ndarray,
              top_k: int = 3) -> pd.DataFrame:
    """Building score and top categories for each row of `probs` (images x 365)."""
    probs = np.asarray(probs, dtype=float)
    out = pd.DataFrame({"building_score": probs[:, building_idx].sum(axis=1)})
    order = np.argsort(-probs, axis=1)[:, :top_k]
    for k in range(top_k):
        out[f"top{k + 1}"] = [categories[i] for i in order[:, k]]
        out[f"top{k + 1}_p"] = probs[np.arange(len(probs)), order[:, k]].round(4)
    out["building_score"] = out["building_score"].round(4)
    return out

def decide(building_score, threshold: float) -> np.ndarray:
    """True where the image is kept."""
    return np.asarray(building_score, dtype=float) >= threshold

def clean_state_dict(checkpoint: dict) -> dict:
    """Weights from a Places365 checkpoint, without the 'module.' prefix from DataParallel."""
    state = checkpoint.get("state_dict", checkpoint)
    return {k.removeprefix("module."): v for k, v in state.items()}

class Places365Classifier:
    """ResNet (or other torchvision architecture) with Places365 weights, on CPU or GPU."""

    def __init__(self, weights_path: Path | str, arch: str = "resnet50", device: str | None = None):
        import torch
        import torchvision
        from torchvision import transforms

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = getattr(torchvision.models, arch)(num_classes=365)
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(clean_state_dict(checkpoint))
        self.model = model.eval().to(self.device)
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    def predict(self, paths: list[Path | str], batch_size: int = 32) -> np.ndarray:
        """Class probabilities (len(paths) x 365)."""
        from PIL import Image

        out = []
        with self.torch.no_grad():
            for start in range(0, len(paths), batch_size):
                batch = []
                for p in paths[start:start + batch_size]:
                    with Image.open(p) as img:
                        batch.append(self.transform(img.convert("RGB")))  # some images are greyscale
                x = self.torch.stack(batch).to(self.device)
                out.append(self.torch.softmax(self.model(x), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, 365))
