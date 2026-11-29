
import argparse
from pathlib import Path

import torch
import pandas as pd

from PIL import Image
from torchvision import transforms

from rope_vae.model import VAE


# Configuration
LATENT_DIM = 32
BATCH_SIZE = 32
DEVICE = torch.device("cpu")

PATCH_WIDTH = 128
PATCH_HEIGHT = 64

PROJECT_ROOT = Path(__file__).resolve().parent

CHECKPOINT = PROJECT_ROOT / "checkpoints" / "best_vae.pt"

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def load_model():

    model = VAE(latent_dim=LATENT_DIM).to(DEVICE)

    model.load_state_dict(
        torch.load(
            CHECKPOINT,
            map_location=DEVICE
        )
    )

    model.eval()

    return model


def score_images(image_folder, output_file):

    image_folder = Path(image_folder)
    output_file = Path(output_file)

    if not image_folder.is_dir():
        raise ValueError(
            f"Image folder does not exist: {image_folder}"
        )

    # Find supported image files
    files = sorted(
        path for path in image_folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        raise ValueError("No supported images found.")

    print(f"Found {len(files)} images.")

    model = load_model()

    transform = transforms.ToTensor()

    results = []

    with torch.no_grad():

        for start in range(0, len(files), BATCH_SIZE):

            batch_files = files[
                start:start + BATCH_SIZE
            ]

            images = []

            for path in batch_files:

                with Image.open(path) as image:

                    image = image.convert("RGB")

                    if image.size != (
                        PATCH_WIDTH, PATCH_HEIGHT
                    ):
                        raise ValueError(
                            f"Incorrect image size: "
                            f"{path.name}, {image.size}"
                        )

                    images.append(transform(image))

            batch = torch.stack(images).to(DEVICE)

            # Deterministic reconstruction
            mu, logvar = model.encoder(batch)

            reconstructed = model.decoder(mu)

            # Selected L1 anomaly score
            scores = (
                (batch - reconstructed)
                .abs()
                .flatten(start_dim=1)
                .sum(dim=1)
                .cpu()
                .tolist()
            )

            for path, score in zip(
                batch_files, scores
            ):

                results.append({
                    "file": path.name,
                    "score": score
                })

    # Required two-column CSV format
    df = pd.DataFrame(
        results,
        columns=["file", "score"]
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output_file, index=False)

    print(f"Scored {len(df)} images.")
    print(f"Results saved to {output_file}")


def main():

    parser = argparse.ArgumentParser(
        description="VAE rope anomaly detection"
    )

    parser.add_argument(
        "--images",
        required=True,
        help="Folder containing rectified rope patches"
    )

    parser.add_argument(
        "--out",
        required=True,
        help="Output CSV file"
    )

    args = parser.parse_args()

    score_images(args.images, args.out)


if __name__ == "__main__":
    main()
