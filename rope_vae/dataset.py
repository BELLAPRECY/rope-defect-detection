
from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class RopeDataset(Dataset):

    def __init__(self, root):
        self.root = Path(root)
        self.labels = pd.read_csv(
            self.root / "labels.csv"
        )
        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        row = self.labels.iloc[idx]

        image_path = self.root / row["file"]
        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)
        label = int(row["label"])

        return image, label
if __name__ == "__main__":

    train_dataset = RopeDataset("data/train")

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    images, labels = next(iter(train_loader))

    print("Training patches:", len(train_dataset))
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Minimum pixel value:", images.min().item())
    print("Maximum pixel value:", images.max().item())