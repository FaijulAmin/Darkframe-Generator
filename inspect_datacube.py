#!/usr/bin/env python3
"""
inspect_datacube.py
Quick inspection tool for .npy data cubes.
Reports shape, dtype, min/max values, and a few slices to understand the structure.
"""

import numpy as np
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Inspect a .npy datacube")
    parser.add_argument("npy_file", help="Path to the .npy file (e.g., data/darkcube.npy)")
    args = parser.parse_args()

    npy_path = Path(args.npy_file)
    if not npy_path.exists():
        print(f"❌ File not found: {npy_path.resolve()}")
        return

    # Load array
    cube = np.load(npy_path, mmap_mode="r")
    print(f"✅ Loaded: {npy_path.name}")
    print(f"📁 Location: {npy_path.resolve().parent}\n")

    # Basic info
    print("📊 Array info:")
    print(f"  Shape: {cube.shape}")
    print(f"  Dtype: {cube.dtype}")
    print(f"  Size: {cube.size:,} elements")
    print(f"  Memory (approx): {cube.nbytes / 1e6:.2f} MB")

    # Stats
    try:
        print(f"  Min: {np.min(cube)}")
        print(f"  Max: {np.max(cube)}")
        print(f"  Mean: {np.mean(cube):.3f}")
        print(f"  Std: {np.std(cube):.3f}")
    except Exception as e:
        print(f"  ⚠️ Could not compute stats: {e}")

    # Axis guess
    if cube.ndim == 2:
        print("\n🧠 Guess: single 2D frame (height x width)")
    elif cube.ndim == 3:
        N, H, W = cube.shape
        print(f"\n🧠 Guess: {N} frames of size {H}×{W}")
        print("  Likely axis order: [frame, y, x]")
        print("  You can confirm by plotting with matplotlib:\n"
              "    import matplotlib.pyplot as plt\n"
              "    plt.imshow(cube[0], cmap='gray')\n"
              "    plt.show()")
    else:
        print("\n⚠️ Unusual shape — not 2D or 3D; check metadata if available.")

if __name__ == "__main__":
    main()
