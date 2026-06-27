from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import medmnist
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients, LayerAttribution, LayerGradCam
from medmnist import INFO
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class ExperimentConfig:
    dataset_name: str
    model_name: str
    image_size: int = 64
    batch_size: int = 128
    epochs: int = 6
    lr: float = 1e-3
    weight_decay: float = 1e-4
    pretrained: bool = True
    freeze_backbone: bool = True
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None
    num_workers: int = 2
    seed: int = 666
    use_train_augmentation: bool = False
    use_class_weights: bool = False
    label_smoothing: float = 0.0
    monitor_metric: str = "accuracy"


class OriginalMedMNISTNet(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(16, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer5 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def subset_dataset(dataset: Any, max_samples: int | None, seed: int) -> Any:
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=max_samples, replace=False)
    indices.sort()
    return Subset(dataset, indices.tolist())


def unwrap_dataset(dataset: Any) -> tuple[Any, list[int] | None]:
    if isinstance(dataset, Subset):
        return dataset.dataset, dataset.indices
    return dataset, None


def dataset_labels(dataset: Any) -> np.ndarray:
    base_dataset, indices = unwrap_dataset(dataset)
    labels = np.asarray(base_dataset.labels).reshape(-1)
    if indices is not None:
        labels = labels[np.asarray(indices)]
    return labels.astype(int)


def build_transforms(config: ExperimentConfig, in_channels: int) -> tuple[transforms.Compose, transforms.Compose, list[float], list[float]]:
    if config.model_name == "resnet18" and config.pretrained:
        mean = IMAGENET_MEAN if in_channels == 3 else [IMAGENET_MEAN[0]]
        std = IMAGENET_STD if in_channels == 3 else [IMAGENET_STD[0]]
    else:
        mean = [0.5] * in_channels
        std = [0.5] * in_channels

    train_transforms: list[Any] = []
    if config.use_train_augmentation:
        train_transforms.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(degrees=20),
            ]
        )
        if in_channels == 3:
            train_transforms.append(
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02)
            )
    train_transforms.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_transforms = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return transforms.Compose(train_transforms), eval_transforms, mean, std


def load_datasets(config: ExperimentConfig) -> tuple[dict[str, Any], Any, Any, Any, DataLoader, DataLoader, DataLoader]:
    info = INFO[config.dataset_name]
    in_channels = int(info["n_channels"])
    num_classes = len(info["label"])
    class_names = [info["label"][str(i)] for i in range(num_classes)]
    train_transform, eval_transform, mean, std = build_transforms(config, in_channels)

    DataClass = getattr(medmnist, info["python_class"])
    train_dataset = DataClass(split="train", transform=train_transform, download=True, size=config.image_size)
    val_dataset = DataClass(split="val", transform=eval_transform, download=True, size=config.image_size)
    test_dataset = DataClass(split="test", transform=eval_transform, download=True, size=config.image_size)

    train_dataset = subset_dataset(train_dataset, config.max_train_samples, config.seed)
    val_dataset = subset_dataset(val_dataset, config.max_val_samples, config.seed + 1)
    test_dataset = subset_dataset(test_dataset, config.max_test_samples, config.seed + 2)

    loader_kwargs = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    meta = {
        "dataset_name": config.dataset_name,
        "task": info["task"],
        "in_channels": in_channels,
        "num_classes": num_classes,
        "class_names": class_names,
        "mean": mean,
        "std": std,
        "n_samples": {
            "train": len(train_dataset),
            "val": len(val_dataset),
            "test": len(test_dataset),
        },
    }
    return meta, train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader


class AdaptiveMedNet(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, base_channels: int = 32) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.30),
            nn.Linear(c3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model(config: ExperimentConfig, in_channels: int, num_classes: int) -> tuple[nn.Module, nn.Module]:
    if config.model_name == "original_net":
        if config.image_size != 28:
            raise ValueError("original_net only supports image_size=28 because of its fixed classifier shape.")
        model = OriginalMedMNISTNet(in_channels=in_channels, num_classes=num_classes)
        target_layer = model.layer5[0]
        return model, target_layer

    if config.model_name == "adaptive_cnn":
        model = AdaptiveMedNet(in_channels=in_channels, num_classes=num_classes)
        target_layer = model.features[-3]
        return model, target_layer

    if config.model_name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if config.pretrained else None
        try:
            model = resnet18(weights=weights)
        except Exception:
            model = resnet18(weights=None)
            config.pretrained = False

        if in_channels == 1:
            old_conv = model.conv1
            new_conv = nn.Conv2d(
                1,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
            model.conv1 = new_conv

        if config.freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
            for param in model.layer4.parameters():
                param.requires_grad = True

        model.fc = nn.Linear(model.fc.in_features, num_classes)
        target_layer = model.layer4[-1].conv2
        return model, target_layer

    raise ValueError(f"Unsupported model: {config.model_name}")


def choose_loss(
    task: str,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> nn.Module:
    if task == "multi-label, binary-class":
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)


def prepare_targets(labels: torch.Tensor, task: str) -> torch.Tensor:
    if task == "multi-label, binary-class":
        return labels.float()
    return labels.squeeze().long()


def predict_from_outputs(outputs: torch.Tensor, task: str) -> torch.Tensor:
    if task == "multi-label, binary-class":
        return (torch.sigmoid(outputs) >= 0.5).long()
    return outputs.argmax(dim=1)


def compute_scores(y_true: np.ndarray, y_pred: np.ndarray, task: str) -> dict[str, float]:
    if task == "multi-label, binary-class":
        accuracy = float((y_true == y_pred).all(axis=1).mean())
        return {"accuracy": accuracy, "macro_f1": float("nan")}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    task: str,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    is_train = optimizer is not None
    model.train(mode=is_train)
    total_loss = 0.0
    y_true_batches: list[np.ndarray] = []
    y_pred_batches: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            targets = prepare_targets(labels.to(device), task)
            outputs = model(images)
            loss = criterion(outputs, targets)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            predictions = predict_from_outputs(outputs, task)
            y_true_batches.append(targets.detach().cpu().numpy())
            y_pred_batches.append(predictions.detach().cpu().numpy())

    y_true = np.concatenate(y_true_batches, axis=0)
    y_pred = np.concatenate(y_pred_batches, axis=0)
    metrics = compute_scores(y_true, y_pred, task)
    metrics["loss"] = total_loss / len(loader.dataset)
    metrics["y_true"] = y_true
    metrics["y_pred"] = y_pred
    return metrics


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    task: str,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    monitor_metric: str = "accuracy",
) -> tuple[nn.Module, list[dict[str, float]]]:
    criterion = choose_loss(task, class_weights=class_weights, label_smoothing=label_smoothing).to(device)
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    history: list[dict[str, float]] = []
    best_model = copy.deepcopy(model.state_dict())
    best_score = -1.0

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, task, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, device, task)
        current_score = float(val_metrics["macro_f1"] if monitor_metric == "macro_f1" else val_metrics["accuracy"])
        scheduler.step(current_score)

        epoch_stats = {
            "epoch": epoch,
            "train_loss": float(train_metrics["loss"]),
            "train_acc": float(train_metrics["accuracy"]),
            "train_macro_f1": float(train_metrics["macro_f1"]),
            "val_loss": float(val_metrics["loss"]),
            "val_acc": float(val_metrics["accuracy"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "monitor_score": current_score,
        }
        history.append(epoch_stats)
        print(
            f"[{epoch:02d}/{epochs}] "
            f"train_loss={epoch_stats['train_loss']:.4f} "
            f"train_acc={epoch_stats['train_acc']:.4f} "
            f"val_loss={epoch_stats['val_loss']:.4f} "
            f"val_acc={epoch_stats['val_acc']:.4f}"
        )

        if current_score > best_score:
            best_score = current_score
            best_model = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model)
    return model, history


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    task: str,
    device: torch.device,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> dict[str, Any]:
    criterion = choose_loss(task, class_weights=class_weights, label_smoothing=label_smoothing).to(device)
    metrics = run_epoch(model, loader, criterion, device, task)
    return {
        "loss": float(metrics["loss"]),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "y_true": metrics["y_true"],
        "y_pred": metrics["y_pred"],
    }


def denormalize_image(image_tensor: torch.Tensor, mean: list[float], std: list[float]) -> np.ndarray:
    mean_tensor = torch.tensor(mean, dtype=image_tensor.dtype).view(-1, 1, 1)
    std_tensor = torch.tensor(std, dtype=image_tensor.dtype).view(-1, 1, 1)
    image = image_tensor.cpu() * std_tensor + mean_tensor
    image = image.clamp(0.0, 1.0).numpy()
    if image.shape[0] == 1:
        return image[0]
    return np.transpose(image, (1, 2, 0))


def plot_training_curves(history: list[dict[str, float]], output_path: Path) -> None:
    frame = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(frame["epoch"], frame["train_loss"], label="train")
    axes[0].plot(frame["epoch"], frame["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(frame["epoch"], frame["train_acc"], label="train")
    axes[1].plot(frame["epoch"], frame["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_examples(
    dataset: Any,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    mean: list[float],
    std: list[float],
    output_path: Path,
    per_group: int = 5,
) -> None:
    correct_idx = np.where(y_true.flatten() == y_pred.flatten())[0][:per_group]
    wrong_idx = np.where(y_true.flatten() != y_pred.flatten())[0][:per_group]
    selected = [("Correct", correct_idx), ("Wrong", wrong_idx)]

    fig, axes = plt.subplots(2, per_group, figsize=(3 * per_group, 6))
    for row, (title, indices) in enumerate(selected):
        for col in range(per_group):
            ax = axes[row, col]
            if col >= len(indices):
                ax.axis("off")
                continue
            image, label = dataset[int(indices[col])]
            image_np = denormalize_image(image, mean, std)
            ax.imshow(image_np, cmap="gray" if image_np.ndim == 2 else None)
            true_id = int(np.asarray(label).squeeze())
            pred_id = int(y_pred[int(indices[col])].squeeze())
            ax.set_title(f"{title}\nT: {class_names[true_id]}\nP: {class_names[pred_id]}", fontsize=8)
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > heatmap.min():
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    return heatmap


def plot_explainability(
    model: nn.Module,
    target_layer: nn.Module,
    dataset: Any,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    mean: list[float],
    std: list[float],
    device: torch.device,
    output_path: Path,
    num_examples: int = 4,
) -> None:
    model.eval()
    integrated_gradients = IntegratedGradients(model)
    gradcam = LayerGradCam(model, target_layer)

    correct_idx = np.where(y_true.flatten() == y_pred.flatten())[0][:num_examples]
    if len(correct_idx) == 0:
        return

    fig, axes = plt.subplots(len(correct_idx), 3, figsize=(10, 3 * len(correct_idx)))
    if len(correct_idx) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, sample_idx in enumerate(correct_idx):
        image, label = dataset[int(sample_idx)]
        input_tensor = image.unsqueeze(0).to(device)
        target = int(np.asarray(label).squeeze())

        with torch.enable_grad():
            ig_attr = integrated_gradients.attribute(input_tensor, target=target, n_steps=32)
            gc_attr = gradcam.attribute(input_tensor, target=target, relu_attributions=True)

        gc_attr = LayerAttribution.interpolate(gc_attr, image.shape[1:]).squeeze(0).detach().cpu().numpy()
        ig_heatmap = ig_attr.squeeze(0).detach().cpu().abs().mean(dim=0).numpy()
        gc_heatmap = np.abs(gc_attr).mean(axis=0)

        image_np = denormalize_image(image, mean, std)
        ig_heatmap = normalize_heatmap(ig_heatmap)
        gc_heatmap = normalize_heatmap(gc_heatmap)

        axes[row, 0].imshow(image_np, cmap="gray" if image_np.ndim == 2 else None)
        axes[row, 0].set_title(f"Original\n{class_names[target]}", fontsize=9)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(image_np, cmap="gray" if image_np.ndim == 2 else None)
        axes[row, 1].imshow(ig_heatmap, cmap="inferno", alpha=0.45)
        axes[row, 1].set_title("Integrated Gradients", fontsize=9)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(image_np, cmap="gray" if image_np.ndim == 2 else None)
        axes[row, 2].imshow(gc_heatmap, cmap="jet", alpha=0.40)
        axes[row, 2].set_title("Grad-CAM", fontsize=9)
        axes[row, 2].axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_experiment(config: ExperimentConfig, output_root: Path, device: torch.device) -> dict[str, Any]:
    experiment_dir = output_root / config.dataset_name / config.model_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {config.dataset_name} | {config.model_name} ===")
    meta, _, _, test_dataset, train_loader, val_loader, test_loader = load_datasets(config)
    model, target_layer = build_model(config, meta["in_channels"], meta["num_classes"])
    model = model.to(device)
    class_weights = None
    if config.use_class_weights and meta["task"] != "multi-label, binary-class":
        labels = dataset_labels(train_loader.dataset)
        counts = np.bincount(labels, minlength=meta["num_classes"]).astype(np.float32)
        counts[counts == 0] = 1.0
        weights = counts.sum() / (len(counts) * counts)
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        task=meta["task"],
        device=device,
        epochs=config.epochs,
        lr=config.lr,
        weight_decay=config.weight_decay,
        class_weights=class_weights,
        label_smoothing=config.label_smoothing,
        monitor_metric=config.monitor_metric,
    )
    test_metrics = evaluate_model(
        model,
        test_loader,
        meta["task"],
        device,
        class_weights=class_weights,
        label_smoothing=config.label_smoothing,
    )

    checkpoint_path = experiment_dir / "model.pt"
    torch.save({"state_dict": model.state_dict(), "config": asdict(config), "meta": meta}, checkpoint_path)

    plot_training_curves(history, experiment_dir / "training_curves.png")
    plot_prediction_examples(
        dataset=test_dataset,
        y_true=test_metrics["y_true"],
        y_pred=test_metrics["y_pred"],
        class_names=meta["class_names"],
        mean=meta["mean"],
        std=meta["std"],
        output_path=experiment_dir / "prediction_examples.png",
    )
    plot_explainability(
        model=model,
        target_layer=target_layer,
        dataset=test_dataset,
        y_true=test_metrics["y_true"],
        y_pred=test_metrics["y_pred"],
        class_names=meta["class_names"],
        mean=meta["mean"],
        std=meta["std"],
        device=device,
        output_path=experiment_dir / "xai_examples.png",
    )

    metrics = {
        "dataset_name": config.dataset_name,
        "model_name": config.model_name,
        "task": meta["task"],
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "test_loss": test_metrics["loss"],
        "image_size": config.image_size,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "pretrained": config.pretrained,
        "freeze_backbone": config.freeze_backbone,
        "use_train_augmentation": config.use_train_augmentation,
        "use_class_weights": config.use_class_weights,
        "label_smoothing": config.label_smoothing,
        "monitor_metric": config.monitor_metric,
        "n_train": meta["n_samples"]["train"],
        "n_val": meta["n_samples"]["val"],
        "n_test": meta["n_samples"]["test"],
        "artifacts": {
            "checkpoint": str(checkpoint_path),
            "training_curves": str(experiment_dir / "training_curves.png"),
            "prediction_examples": str(experiment_dir / "prediction_examples.png"),
            "xai_examples": str(experiment_dir / "xai_examples.png"),
        },
    }

    with (experiment_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    with (experiment_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print(
        f"test_acc={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} "
        f"saved_to={experiment_dir}"
    )
    return metrics


def collect_all_metrics(output_root: Path) -> list[dict[str, Any]]:
    metrics = []
    for metrics_path in sorted(output_root.glob("*/*/metrics.json")):
        with metrics_path.open("r", encoding="utf-8") as handle:
            metrics.append(json.load(handle))
    return metrics


def default_experiments(quick: bool) -> list[ExperimentConfig]:
    if quick:
        return [
            ExperimentConfig(
                dataset_name="dermamnist",
                model_name="adaptive_cnn",
                epochs=4,
                batch_size=128,
                lr=1e-3,
                pretrained=False,
                freeze_backbone=False,
                max_train_samples=3000,
                max_val_samples=800,
                max_test_samples=1200,
                use_train_augmentation=True,
                use_class_weights=True,
                monitor_metric="macro_f1",
            ),
            ExperimentConfig(
                dataset_name="dermamnist",
                model_name="resnet18",
                epochs=3,
                batch_size=64,
                lr=1e-3,
                freeze_backbone=True,
                max_train_samples=3000,
                max_val_samples=800,
                max_test_samples=1200,
                use_train_augmentation=True,
                use_class_weights=True,
                label_smoothing=0.05,
                monitor_metric="macro_f1",
            ),
            ExperimentConfig(
                dataset_name="bloodmnist",
                model_name="adaptive_cnn",
                epochs=4,
                batch_size=128,
                lr=1e-3,
                pretrained=False,
                freeze_backbone=False,
                max_train_samples=4000,
                max_val_samples=1000,
                max_test_samples=1500,
                use_train_augmentation=True,
            ),
            ExperimentConfig(
                dataset_name="bloodmnist",
                model_name="resnet18",
                epochs=3,
                batch_size=64,
                lr=1e-3,
                freeze_backbone=True,
                max_train_samples=4000,
                max_val_samples=1000,
                max_test_samples=1500,
                use_train_augmentation=True,
                label_smoothing=0.05,
            ),
        ]

    return [
            ExperimentConfig(
                dataset_name="dermamnist",
                model_name="adaptive_cnn",
                epochs=8,
                batch_size=128,
                lr=1e-3,
                pretrained=False,
                freeze_backbone=False,
                use_train_augmentation=True,
                use_class_weights=True,
                monitor_metric="macro_f1",
            ),
            ExperimentConfig(
                dataset_name="dermamnist",
                model_name="resnet18",
                epochs=10,
                batch_size=64,
                lr=3e-4,
                freeze_backbone=False,
                use_train_augmentation=True,
                use_class_weights=True,
                label_smoothing=0.05,
                monitor_metric="macro_f1",
            ),
        ExperimentConfig(
                dataset_name="bloodmnist",
                model_name="adaptive_cnn",
                epochs=8,
                batch_size=128,
                lr=1e-3,
                pretrained=False,
                freeze_backbone=False,
                use_train_augmentation=True,
            ),
        ExperimentConfig(
                dataset_name="bloodmnist",
                model_name="resnet18",
                epochs=5,
                batch_size=64,
                lr=8e-4,
                freeze_backbone=True,
                use_train_augmentation=True,
                label_smoothing=0.05,
            ),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MedMNIST interpretability assignment runner")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--quick", action="store_true", help="Run smaller CPU-friendly experiments")
    parser.add_argument("--dataset")
    parser.add_argument("--model", choices=["original_net", "adaptive_cnn", "resnet18"])
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--unfreeze-backbone", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--class-weights", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--monitor", choices=["accuracy", "macro_f1"], default="accuracy")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(666)
    device = get_device()
    print(f"Using device: {device}")
    args.output_root.mkdir(parents=True, exist_ok=True)

    if args.dataset and args.model:
        config = ExperimentConfig(
            dataset_name=args.dataset,
            model_name=args.model,
            image_size=args.image_size,
            epochs=args.epochs or 6,
            batch_size=args.batch_size or (64 if args.model == "resnet18" else 128),
            lr=args.lr or (8e-4 if args.model == "resnet18" else 1e-3),
            pretrained=not args.no_pretrained if args.model == "resnet18" else False,
            freeze_backbone=not args.unfreeze_backbone if args.model == "resnet18" else False,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            max_test_samples=args.max_test_samples,
            use_train_augmentation=args.augment,
            use_class_weights=args.class_weights,
            label_smoothing=args.label_smoothing,
            monitor_metric=args.monitor,
        )
        results = [run_experiment(config, args.output_root, device)]
    else:
        results = []
        for config in default_experiments(quick=args.quick):
            results.append(run_experiment(config, args.output_root, device))

    all_results = collect_all_metrics(args.output_root)
    summary = pd.DataFrame(all_results).sort_values(["dataset_name", "model_name"]).reset_index(drop=True)
    summary_path = args.output_root / "summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved summary to {summary_path}")
    print(summary[["dataset_name", "model_name", "accuracy", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
