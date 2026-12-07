"""Train a small PathMNIST CNN and export the static Tissue Lens demo."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import urllib.request

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

CLASSES = [
    "Adipose", "Background", "Debris", "Lymphocytes", "Mucus",
    "Smooth muscle", "Normal colon mucosa", "Cancer-associated stroma",
    "Colorectal adenocarcinoma epithelium",
]
URL = "https://zenodo.org/records/10519652/files/pathmnist.npz"
DATA_MD5 = "a8b06965200029087d5bd730944a56c1"
ROOT = Path(__file__).resolve().parent


class TissueCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(),
        )
        self.classifier = nn.Linear(64, len(CLASSES))

    def logits(self, features):
        return self.classifier(features.mean(dim=(2, 3)))

    def forward(self, images):
        return self.logits(self.features(images))


def check_dataset(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "md5").hexdigest()
    if digest != DATA_MD5:
        raise ValueError(f"Checksum mismatch for {path}. Download PathMNIST from {URL}.")


def dataset(path, splits):
    if path.exists():
        check_dataset(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as target:
            temporary = Path(target.name)
        try:
            urllib.request.urlretrieve(URL, temporary)
            check_dataset(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as archive:
        return {
            split: (torch.from_numpy(archive[f"{split}_images"]).permute(0, 3, 1, 2),
                    torch.from_numpy(archive[f"{split}_labels"].reshape(-1)).long())
            for split in splits
        }


def preprocess(images):
    return images.float().div(255)


def grayscale(images):
    weights = images.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)
    return (images * weights).sum(dim=1, keepdim=True).expand_as(images)


@torch.inference_mode()
def probabilities(model, images, gray=False):
    batches = []
    model.eval()
    for batch in images.split(256):
        batch = preprocess(batch)
        if gray:
            batch = grayscale(batch)
        batches.append(model(batch).softmax(dim=1))
    return torch.cat(batches)


def grad_cam(model, image, target):
    features = model.features(image)
    score = model.logits(features)[0, target]
    gradients, = torch.autograd.grad(score, features)
    heat = (gradients.mean(dim=(2, 3), keepdim=True) * features).sum(dim=1, keepdim=True)
    heat = F.interpolate(heat.relu(), size=(28, 28), mode="bilinear", align_corners=False)
    heat = heat.detach().squeeze()
    return heat / heat.max().clamp_min(1e-8)


def metrics(probs, labels):
    predicted = probs.argmax(dim=1)
    size = len(CLASSES)
    counts = torch.bincount(labels * size + predicted, minlength=size * size).reshape(size, size)
    true_positives = counts.diag()
    f1 = 2 * true_positives / (counts.sum(0) + counts.sum(1)).clamp_min(1)
    return {"accuracy": predicted.eq(labels).float().mean().item(),
            "macroF1": f1.mean().item(), "confusion": counts.tolist()}


def write_case_images(model, image, index, color_probs, gray_probs, assets):
    original = preprocess(image.unsqueeze(0))
    variants = {"color": (original, color_probs), "gray": (grayscale(original), gray_probs)}
    result = {}
    for name, (patch, probs) in variants.items():
        heat = grad_cam(model, patch, int(probs.argmax()))
        pixels = patch[0].permute(1, 2, 0).numpy()
        warm = np.array([1., .49, .09])
        alpha = heat.numpy()[..., None] * .68
        for view, rgb in (("input", pixels), ("cam", pixels * (1 - alpha) + warm * alpha)):
            Image.fromarray(np.rint(rgb * 255).astype("uint8")).save(assets / f"{index}-{name}-{view}.png")
        result[name] = probs.tolist()
    return result


def evaluate(model, images, labels):
    scores = {"color": probabilities(model, images),
              "gray": probabilities(model, images, gray=True)}
    report = {name: metrics(values, labels) for name, values in scores.items()}
    report["testCount"] = len(labels)
    report["flipped"] = int(scores["color"].argmax(1).ne(scores["gray"].argmax(1)).sum())
    return report, scores


def print_results(report):
    print(json.dumps({key: report[key] for key in ("testCount", "flipped", "color", "gray")}, indent=2))


def verify(model, data):
    """Compare the saved checkpoint with the bundled report without writing either."""
    source = (ROOT / "docs" / "assets" / "data.js").read_text()
    expected = json.loads(source.strip().removeprefix("window.TISSUE_LENS = ").removesuffix(";"))
    images, labels = data["test"]
    actual, scores = evaluate(model, images, labels)
    print_results(actual)

    mismatches = []
    for key in ("testCount", "flipped"):
        if actual[key] != expected[key]:
            mismatches.append(key)
    for name in scores:
        if actual[name]["confusion"] != expected[name]["confusion"]:
            mismatches.append(f"{name} confusion matrix")
        for key in ("accuracy", "macroF1"):
            if not math.isclose(actual[name][key], expected[name][key], abs_tol=1e-6):
                mismatches.append(f"{name} {key}")
    for case in expected["cases"]:
        index = case["id"]
        if labels[index].item() != case["label"]:
            mismatches.append(f"demo patch {index} label")
        for name, values in scores.items():
            saved = torch.tensor(case[name])
            current = values[index]
            if saved.argmax() != current.argmax() or not torch.allclose(saved, current, atol=2e-5, rtol=0):
                mismatches.append(f"demo patch {index} {name} scores")

    val_images, val_labels = data["val"]
    val_accuracy = probabilities(model, val_images).argmax(1).eq(val_labels).float().mean().item()
    best = max(expected["history"], key=lambda entry: entry["valAccuracy"])
    if (best["epoch"] != expected["settings"]["bestEpoch"]
            or not math.isclose(val_accuracy, best["valAccuracy"], abs_tol=1e-6)):
        mismatches.append("validation checkpoint")
    if mismatches:
        raise SystemExit("Verification failed for " + ", ".join(mismatches))
    print(f"Verified bundled results and demo scores. Epoch {best['epoch']} validation accuracy: {val_accuracy:.2%}.")


def export_demo(model, images, labels, history, settings):
    evaluation, scores = evaluate(model, images, labels)
    color, gray = scores["color"], scores["gray"]
    correct = color.argmax(1).eq(labels)
    gray_correct = gray.argmax(1).eq(labels)
    # Select examples for inspection after evaluation. Keep them out of model selection.
    chosen = []
    for label in range(len(CLASSES)):
        positions = torch.where(labels == label)[0]
        groups = [positions[correct[positions]], positions[~correct[positions]],
                  positions[(correct & ~gray_correct)[positions]]]
        for group in groups:
            fresh = [int(i) for i in group if int(i) not in chosen]
            if fresh:
                chosen.append(fresh[0])

    assets = ROOT / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    cases = [
        {"id": index, "label": int(labels[index]),
         **write_case_images(model, images[index], index, color[index], gray[index], assets)}
        for index in chosen
    ]
    report = {
        "labels": CLASSES, "cases": cases, **evaluation,
        "history": history, "settings": settings,
    }
    (assets / "data.js").write_text("window.TISSUE_LENS = " + json.dumps(report) + ";\n")
    print_results(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "pathmnist.npz")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--train-size", type=int, default=24000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--verify", action="store_true", help="Verify the saved checkpoint and demo report")
    args = parser.parse_args()
    if min(args.epochs, args.train_size, args.threads) < 1:
        parser.error("epochs, train-size, and threads must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    checkpoint = ROOT / "tissue_cnn.pt"
    if args.verify:
        model = TissueCNN()
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        verify(model, dataset(args.data, ("val", "test")))
        return
    data = dataset(args.data, ("train", "val"))
    images, labels = data["train"]
    sample = torch.randperm(len(labels))[:args.train_size]
    loader = DataLoader(TensorDataset(images[sample], labels[sample]), batch_size=128, shuffle=True)
    model = TissueCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.
        for batch, target in loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(preprocess(batch)), target)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(target)
        schedule.step()
        val_images, val_labels = data["val"]
        accuracy = probabilities(model, val_images).argmax(1).eq(val_labels).float().mean().item()
        history.append({"epoch": epoch, "loss": loss_total / len(sample), "valAccuracy": accuracy})
        if accuracy > best:
            best = accuracy
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
        print(f"Epoch {epoch:2d} | loss {history[-1]['loss']:.3f} | val accuracy {accuracy:.1%}", flush=True)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    export_demo(model, *dataset(args.data, ("test",))["test"], history, {
        "seed": args.seed, "trainCount": len(sample), "valCount": len(data["val"][1]),
        "bestEpoch": best_epoch, "parameters": sum(p.numel() for p in model.parameters()),
    })


if __name__ == "__main__":
    main()
