#!/usr/bin/env python3

#Following script creates a darkframe *datacube* with shape (512, 512, 176), and saves it.


import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime  
#Makes sure the output files are unique

try:
    from convenience_functions import show_image
except ImportError:
    show_image = None

try:
    plt.style.use('guide.mplstyle')
except Exception:
    plt.style.use('default')

# -------------------
# Parameters 
# -------------------
H, W, N = 512, 512, 176       # frames last
gain = 1.0                    # electrons per ADU
read_electrons = 5.0          # RMS read noise (e-)
bias_level = 1100.0          # ADU
dark_current_e_per_px_s = 0.1 # e- / px / s
exposure_s = 100.0            # seconds
use_hot_pixels = True         # include a tiny fraction of hot pixels

# Saves images into darkframe_out folder
out_dir = Path("darkframe_out")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "darkcube_512x512x176.npy"
preview_png = out_dir / "darkcube_preview_frame0.png"
# ---------------------------------------------

# -------------------
# Functions 
# -------------------

def read_noise(image, amount, gain=1):
    """
    Generate simulated read noise.

    Parameters
    ----------
    image: numpy array
        Image whose shape the noise array should match.
    amount : float
        Amount of read noise, in electrons.
    gain : float, optional
        Gain of the camera, in units of electrons/ADU.
    """
    shape = image.shape
    noise = np.random.normal(scale=amount/gain, size=shape)
    return noise

def bias(image, value, realistic=False):
    """
    Generate simulated bias image.

    Parameters:

    image: numpy array
        Image whose shape the bias array should match.
    value: float
        Bias level to add.
    realistic : bool, optional
        If True, add some columns with somewhat higher bias value (a not uncommon thing)
    """
    bias_im = np.zeros_like(image, dtype=np.float32) + value

    if realistic:
        shape = image.shape
        number_of_colums = 5

        rng = np.random.RandomState(seed=8392)
        columns = rng.randint(0, shape[1], size=number_of_colums)
        col_pattern = rng.randint(0, int(0.1 * value), size=shape[0])

        for c in columns:
            bias_im[:, c] = value + col_pattern

    return bias_im

def dark_current(image, current, exposure_time, gain=1.0, hot_pixels=False):
    """
    Simulate dark current in a CCD, optionally including hot pixels.

    Parameters
    ----------
    image : numpy array
        Image whose shape the dark array should match (2-D).
    current : float
        Dark current, in electrons/pixel/second.
    exposure_time : float
        Length of the simulated exposure, in seconds.
    gain : float, optional
        Gain of the camera, in units of electrons/ADU.
    hot_pixels : bool, optional
        If True, set a tiny fraction of pixels as "hot".
    """
    base_current = current * exposure_time / gain  
    # expected counts per pixel
    dark_im = np.random.poisson(base_current, size=image.shape).astype(np.float32)

    if hot_pixels:
        y_max, x_max = dark_im.shape
        n_hot = int(0.0001 * x_max * y_max)  
        # ~0.01% exaggerated to be visible
        rng = np.random.RandomState(16201649)
        hot_x = rng.randint(0, x_max, size=n_hot)
        hot_y = rng.randint(0, y_max, size=n_hot)
        hot_current = 10000 * current
        dark_im[hot_y, hot_x] = (hot_current * exposure_time / gain)

    return dark_im


# Build the datacube (frames last)

def main():
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_out_path = out_dir / f"darkcube_512x512x176_{timestamp}.npy"
    run_preview_png = out_dir / f"darkcube_preview_frame0_{timestamp}.png"
   
    counter = 1

    while run_out_path.exists() or run_preview_png.exists():
        run_out_path = out_dir / f"darkcube_512x512x176_{timestamp}_{counter}.npy"
        run_preview_png = out_dir / f"darkcube_preview_frame0_{timestamp}_{counter}.png"
        counter += 1

    blank2d = np.zeros((H, W), dtype=np.float32)

    bias_only = bias(blank2d, bias_level, realistic=True)

    cube = np.empty((H, W, N), dtype=np.float32)

    for i in range(N):
        rn = read_noise(blank2d, read_electrons, gain=gain)
        dk = dark_current(blank2d, dark_current_e_per_px_s, exposure_s,
                          gain=gain, hot_pixels=use_hot_pixels)
        cube[..., i] = bias_only + rn + dk

    # save as uint16 
    cube_u16 = np.clip(cube, 0, np.iinfo(np.uint16).max).astype(np.uint16)
    np.save(run_out_path, cube_u16)
    print(f"Saved: {run_out_path.resolve()}")
    print(f"Shape: {cube_u16.shape}, dtype: {cube_u16.dtype}")

    # previews frame
    frame0 = cube_u16[..., 0]
    if show_image is not None:
        show_image(frame0, cmap='gray')
        plt.savefig(run_preview_png, dpi=150)
        plt.show()
        print(f"Preview saved to: {run_preview_png.resolve()}")
    else:
        plt.imshow(frame0, cmap='gray')
        plt.title('Dark frame (frame 0)')
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(run_preview_png, dpi=150)
        plt.show()
        print(f"Preview saved to: {run_preview_png.resolve()}")

if __name__ == "__main__":
    main()
