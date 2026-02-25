import argparse

import torch
import torch.nn as nn

from src.data import get_mnist_loaders
from src.model import DigitCNN
from src.utils import accuracy_from_logits


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0
    running_acc = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        running_acc += accuracy_from_logits(logits, labels) * images.size(0)

    n = len(loader.dataset)
    return running_loss / n, running_acc / n


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MNIST model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, test_loader = get_mnist_loaders(batch_size=args.batch_size)

    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    test_loss, test_acc = evaluate(model, test_loader, device)
    print(f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
