"""
download_cifake.py — Download the CIFAKE dataset from Kaggle.

HOW TO USE:
-----------
1. Go to https://www.kaggle.com/settings → API → "Create New API Token"
   Kaggle gives you an API token string (starts with KGAT_...).

2. Save the token:
   OPTION A — Environment variable (temporary, per-session):
       Windows:  set KAGGLE_API_TOKEN=KGAT_your_token_here
       Linux:    export KAGGLE_API_TOKEN=KGAT_your_token_here

   OPTION B — File (persistent):
       Windows:  Save token to C:\\Users\\<YourUser>\\.kaggle\\access_token
       Linux:    Save token to ~/.kaggle/access_token (chmod 600)

   OPTION C — Legacy kaggle.json (if you have one from before):
       Place kaggle.json in ~/.kaggle/kaggle.json

   Colab:
       import os
       os.environ["KAGGLE_API_TOKEN"] = "KGAT_your_token_here"

3. Run this script:
       python ml/scripts/download_cifake.py

WHAT IT DOES:
- Downloads CIFAKE from Kaggle (jordan-bird/cifake-real-and-ai-generated-synthetic-images)
- Extracts to ml/data/cifake/
- Expected structure after extraction:
    ml/data/cifake/
    ├── train/
    │   ├── REAL/   (50,000 images)
    │   └── FAKE/   (50,000 images)
    └── test/
        ├── REAL/   (10,000 images)
        └── FAKE/   (10,000 images)

PROVENANCE:
- Dataset: CIFAKE: Real and AI-Generated Synthetic Images
- Source: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
- Authors: Jordan J. Bird, Ahmad Lotfi (Nottingham Trent University)
- Paper: Bird, J.J. and Lotfi, A., 2024. "CIFAKE: Image Classification and
         Explainable Identification of AI-Generated Synthetic Images." IEEE Access.
- License: MIT (permits free use, modification, distribution with attribution)
- Real images: sourced from CIFAR-10 (Krizhevsky & Hinton)
- Fake images: generated with Stable Diffusion v1.4
- Resolution: 32x32 pixels RGB
- Total: 120,000 images (60,000 real + 60,000 fake)
"""

import os
import sys
import subprocess
import zipfile
from pathlib import Path


def main() -> None:
    # Determine project root (two levels up from this script)
    script_dir = Path(__file__).resolve().parent          # ml/scripts/
    ml_dir = script_dir.parent                            # ml/
    data_dir = ml_dir / "data" / "cifake"                 # ml/data/cifake/

    # Check if already downloaded
    if (data_dir / "train" / "REAL").is_dir() and (data_dir / "test" / "FAKE").is_dir():
        print(f"[✓] CIFAKE already exists at {data_dir}")
        print("    Delete the folder and re-run if you want to re-download.")
        return

    # Ensure kaggle is installed
    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("[!] kaggle package not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])

    # Download dataset
    print(f"[↓] Downloading CIFAKE to {data_dir}...")
    data_dir.mkdir(parents=True, exist_ok=True)

    # Kaggle API download command
    subprocess.check_call([
        sys.executable, "-m", "kaggle", "datasets", "download",
        "-d", "birdy654/cifake-real-and-ai-generated-synthetic-images",
        "-p", str(data_dir),
        "--unzip"
    ])

    # Verify expected structure
    expected_dirs = [
        data_dir / "train" / "REAL",
        data_dir / "train" / "FAKE",
        data_dir / "test" / "REAL",
        data_dir / "test" / "FAKE",
    ]

    all_found = True
    for d in expected_dirs:
        if d.is_dir():
            count = len(list(d.iterdir()))
            print(f"[✓] {d.relative_to(ml_dir)}: {count} files")
        else:
            print(f"[✗] MISSING: {d.relative_to(ml_dir)}")
            all_found = False

    if all_found:
        print("\n[✓] CIFAKE download complete!")
    else:
        print("\n[!] Some directories are missing. The zip structure may differ.")
        print("    Check the contents of", data_dir)
        print("    Expected: train/REAL, train/FAKE, test/REAL, test/FAKE")


if __name__ == "__main__":
    main()
