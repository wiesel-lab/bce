"""Trains the teacher of Figure 4 on CIFAR10 and saves its soft labels.

Usage:
    python experiments/train_cifar_teacher.py [--epochs 200] [--dry-run]

CIFAR10 is downloaded to data/. The soft labels are saved to
results/cifar10/soft_labels_{train,test}.pkl. Needs a GPU for the full run.
"""
import argparse
import pickle as pkl

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

from common import DATA, RESULTS
from src.cifar import CIFAR_MEAN, CIFAR_STD, SimpleDLA

SEED = 1
BATCH_SIZE = 64
LR = 0.1


def train_epoch(model, loader, optimizer, device, epoch, dry_run):
    model.train()
    criterion = nn.CrossEntropyLoss()
    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = criterion(model(data), target)
        loss.backward()
        optimizer.step()
        if batch_idx % 100 == 0:
            print(f"epoch {epoch} [{batch_idx * len(data)}/{len(loader.dataset)}]  loss {loss.item():.4f}", flush=True)
        if dry_run:
            break


def test(model, loader, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in loader:
            correct += (model(data.to(device)).argmax(dim=1) == target.to(device)).sum().item()
    print(f"test accuracy {100.0 * correct / len(loader.dataset):.2f}%", flush=True)


def save_soft_labels(model, loader, device, path, dry_run):
    # NOTE: the normalization below is the one of the original release. It
    # differs from the normalization used to train the teacher.
    normalize = transforms.Normalize((0.1307,), (0.3081,))
    model.eval()
    images, labels, soft_labels = [], [], []
    with torch.no_grad():
        for data, target in loader:
            output = model(torch.stack([normalize(d) for d in data]).to(device))
            images += list(data.numpy())
            labels += list(target.numpy())
            soft_labels += list(output.cpu().numpy())
            if dry_run:
                break
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pkl.dump([images, labels, soft_labels], f)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true", help="one batch per stage, to check that the script runs")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)

    to_tensor = transforms.ToTensor()
    normalize = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                          to_tensor, normalize])
    test_transform = transforms.Compose([to_tensor, normalize])

    def loader(train, transform, batch_size, shuffle=False):
        dataset = datasets.CIFAR10(DATA, train=train, download=True, transform=transform)
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                                           num_workers=1 if device.type == "cuda" else 0)

    train_loader = loader(True, train_transform, BATCH_SIZE, shuffle=True)
    test_loader = loader(False, test_transform, 1000)

    model = SimpleDLA().to(device)
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, train_loader, optimizer, device, epoch, args.dry_run)
        if not args.dry_run:
            test(model, test_loader, device)
        scheduler.step()

    out = RESULTS / "cifar10"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "teacher.pt")
    save_soft_labels(model, loader(True, to_tensor, 100), device, out / "soft_labels_train.pkl", args.dry_run)
    save_soft_labels(model, loader(False, to_tensor, 100), device, out / "soft_labels_test.pkl", args.dry_run)


if __name__ == "__main__":
    main()
