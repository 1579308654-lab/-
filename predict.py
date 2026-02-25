import argparse

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from src.data import MNIST_MEAN, MNIST_STD
from src.model import DigitCNN


def load_image(path: str) -> torch.Tensor:
    image = Image.open(path).convert("L")

    # 统一尺寸
    image = image.resize((28, 28))

    # 如果背景偏白，数字偏黑，进行反相使其更接近 MNIST（黑底白字）
    extrema = image.getextrema()
    if extrema[1] > 0 and extrema[0] > 127:
        image = ImageOps.invert(image)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )
    return transform(image).unsqueeze(0)


def parse_args():
    parser = argparse.ArgumentParser(description="Predict a digit from image")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    image_tensor = load_image(args.image).to(device)

    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred = int(torch.argmax(probs).item())

    print(f"预测结果: {pred}")
    print("各类别概率:")
    for i, p in enumerate(probs.tolist()):
        print(f"  {i}: {p:.4f}")


if __name__ == "__main__":
    main()
