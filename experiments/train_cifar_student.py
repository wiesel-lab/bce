"""Trains the student of Figure 4 on the teacher's soft labels, with 20 random
crops of every image.

Usage:
    python experiments/train_cifar_student.py --loss {BCE,EMMSE} [--epochs 100]

Requires train_cifar_teacher.py. A checkpoint is saved after every epoch to
results/cifar10/checkpoints/
"""
import argparse

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from common import RESULTS, checkpoint
from src.cifar import SoftLabelsDataset, Student, distillation_loss

SEED = 1
BATCH_SIZE = 16
NUM_CROPS = 20
LR, STEP, GAMMA = 0.01, 30, 0.7


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loss", choices=["BCE", "EMMSE"], required=True)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)

    dataset = SoftLabelsDataset(RESULTS / "cifar10" / "soft_labels_train.pkl", num_crops=NUM_CROPS)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=1 if device.type == "cuda" else 0)
    model = Student().to(device)
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=STEP, gamma=GAMMA)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for data, target, soft_target in loader:
            data, target, soft_target = data.to(device), target.to(device), soft_target.to(device)
            N, num_crops = data.shape[:2]
            optimizer.zero_grad()
            output = model(data.reshape(N * num_crops, *data.shape[2:]))
            loss = distillation_loss(output, target, soft_target, num_crops, bce=args.loss == "BCE")
            loss.backward()
            optimizer.step()
            total += loss.item() * N
        scheduler.step()
        print(f"[{args.loss}] epoch {epoch}  train loss {total / len(dataset):.4f}", flush=True)
        torch.save(model.state_dict(), checkpoint("cifar10", args.loss, epoch))


if __name__ == "__main__":
    main()
