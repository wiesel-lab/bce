"""Test accuracy of the two students of Figure 4 as a function of the number
of test-time augmentation crops, at several training checkpoints.

Usage:
    python experiments/evaluate_cifar_student.py [--epochs 50 60 70 80 90] [--num-crops 1 5 10 15 20]

Requires train_cifar_student.py for both losses.
Output is saved to results/cifar10/accuracy.csv
"""
import argparse

import torch
from torch.utils.data import DataLoader

from common import RESULTS, ROOT, checkpoint
from src.cifar import SoftLabelsDataset, Student, accuracy_over_crops

SEED = 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, nargs="+", default=[50, 60, 70, 80, 90])
    parser.add_argument("--num-crops", type=int, nargs="+", default=[1, 5, 10, 15, 20])
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out = RESULTS / "cifar10" / "accuracy.csv"
    with open(out, "w") as f:
        f.write("loss,epoch,num_crops,accuracy\n")
        for loss in ("BCE", "EMMSE"):
            for epoch in args.epochs:
                model = Student().to(device)
                model.load_state_dict(torch.load(checkpoint("cifar10", loss, epoch), map_location=device))
                for num_crops in args.num_crops:
                    torch.manual_seed(SEED)
                    dataset = SoftLabelsDataset(RESULTS / "cifar10" / "soft_labels_test.pkl", num_crops=num_crops)
                    accuracy = accuracy_over_crops(model, DataLoader(dataset, batch_size=100), device)
                    print(f"{loss} epoch {epoch} crops {num_crops}: {accuracy:.2f}%", flush=True)
                    f.write(f"{loss},{epoch},{num_crops},{accuracy}\n")
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
