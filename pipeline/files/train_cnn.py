import os
import csv
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
from vision_cnn import build_model

RESULT_TRAIN = os.environ.get("RESULT_FILE", "./files/analysis/loss.csv")
RESULT_TEST = os.environ.get("RESULT_FILE_TEST", "./files/analysis/benchmark.csv")
DEBUG_FILE = os.environ.get("DEBUG_FILE", "./files/debug/training_error.txt")


def ensure_parent(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def write_train_row(name: str, steps_losses: list[tuple[int, float]]):
    ensure_parent(RESULT_TRAIN)
    if not os.path.exists(RESULT_TRAIN):
        with open(RESULT_TRAIN, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["name"] + [f"step_{s}" for s, _ in steps_losses]
            writer.writerow(header)
    with open(RESULT_TRAIN, "a", newline="") as f:
        writer = csv.writer(f)
        row = [name] + [f"{loss:.4f}" for _, loss in steps_losses]
        writer.writerow(row)


def write_test_row(name: str, acc: float):
    ensure_parent(RESULT_TEST)
    if not os.path.exists(RESULT_TEST):
        with open(RESULT_TEST, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Model", "CIFAR10_Acc"])
    with open(RESULT_TEST, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name, f"{acc:.4f}"])


def main(run_name: str = "vision_cnn"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform_train = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    transform_test = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    try:
        train_ds = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
        test_ds = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
        train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2)
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2)

        model = build_model(num_classes=10).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)

        steps_losses: list[tuple[int, float]] = []
        model.train()
        max_steps = 1000
        log_steps = [1, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
        step = 0
        running = 0.0
        for epoch in range(2):
            for images, targets in train_loader:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                step += 1
                running = 0.9 * running + 0.1 * loss.item() if step > 1 else loss.item()
                if step in log_steps:
                    steps_losses.append((step, running))
                if step >= max_steps:
                    break
            if step >= max_steps:
                break

        # Evaluate
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, targets in test_loader:
                images, targets = images.to(device), targets.to(device)
                logits = model(images)
                pred = logits.argmax(dim=1)
                correct += (pred == targets).sum().item()
                total += targets.size(0)
        acc = correct / max(1, total)

        write_train_row(run_name, steps_losses)
        write_test_row(run_name, acc)

    except Exception as e:
        ensure_parent(DEBUG_FILE)
        with open(DEBUG_FILE, "w") as f:
            f.write(str(e))
        raise


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", default="vision_cnn")
    args = parser.parse_args()
    main(args.name)