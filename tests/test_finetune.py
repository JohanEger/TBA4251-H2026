import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402  (after importorskip)

from facade.model.finetune import build_finetune_model, cross_validate_finetune, make_transforms  # noqa: E402


def tiny_model(n_classes=2):
    return build_finetune_model("mobilenet_v3_large", None, 2, n_classes)


def test_only_last_blocks_and_head_change():
    model = tiny_model()
    frozen = [p.clone() for p in model.frozen.parameters()]
    bn = [m.running_mean.clone() for m in model.frozen.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    head = model.head[-1].weight.clone()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    model.train()
    model(torch.randn(4, 3, 64, 64)).sum().backward()
    opt.step()
    assert all(torch.equal(a, b) for a, b in zip(frozen, model.frozen.parameters()))
    assert all(torch.equal(a, m.running_mean) for a, m in
               zip(bn, [m for m in model.frozen.modules() if isinstance(m, torch.nn.BatchNorm2d)]))
    assert not torch.equal(head, model.head[-1].weight)
    assert not model.frozen.training and model.trainable.training
    assert model(torch.randn(3, 3, 64, 64)).shape == (3, 2)


def test_transforms_output_size():
    train_tf, test_tf = make_transforms(72, 64, [0.5] * 3, [0.5] * 3)
    im = Image.new("RGB", (96, 72))
    assert train_tf(im).shape == test_tf(im).shape == (3, 64, 64)


def test_cross_validate_finetune_smoke():
    rng = np.random.default_rng(0)
    ids = [f"i{k}" for k in range(12)]
    images = {i: Image.fromarray(rng.integers(0, 255, (72, 96, 3), dtype=np.uint8)) for i in ids}
    groups = np.array([str(k // 2) for k in range(12)])                 # 6 buildings, 2 images each
    y = np.array(["timber", "timber", "non-timber", "non-timber"] * 3)  # one label per building
    folds = np.array([int(g) // 3 for g in groups])                      # both classes in each fold
    settings = dict(epochs=1, lr_backbone=1e-4, lr_head=1e-3, weight_decay=0.0, batch_size=4, seed=0)
    proba, classes, history = cross_validate_finetune(
        images, ids, y, groups, folds, settings, tiny_model,
        make_transforms(72, 64, [0.5] * 3, [0.5] * 3), log=None)
    assert classes.tolist() == ["non-timber", "timber"]
    assert np.allclose(proba.sum(axis=1), 1)
    assert [h["fold"] for h in history] == [0, 1]

    proba, _, _ = cross_validate_finetune(
        images, ids, y, groups, folds, settings, tiny_model,
        make_transforms(72, 64, [0.5] * 3, [0.5] * 3), only_folds=[0], log=None)
    assert np.isnan(proba[folds == 1]).all() and not np.isnan(proba[folds == 0]).any()
