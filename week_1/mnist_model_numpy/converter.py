from pathlib import Path

import numpy as np
import png
from numpy.typing import NDArray


def mnist_to_png(arr: NDArray[np.uint8], path: Path) -> None:
  if arr.shape != (784,):
    raise ValueError(f"mnist_to_png: Expected (784,) NDArray, got {arr.shape}")
  image_2d: NDArray[np.uint8] = arr.reshape(28, 28)
  png.from_array(image_2d, mode="L").save(str(path))


def png_to_mnist(path: Path) -> NDArray[np.uint8]:
  w, h, rows, _ = png.Reader(filename=str(path)).asRGBA8()

  if (w, h) != (28, 28):
    raise ValueError(f"png_to_mnist: Expected 28x28 PNG, got {w}x{h}")

  rgba: NDArray[np.float32] = np.vstack(list(rows)).reshape(h, w, 4).astype(np.float32)

  alpha: NDArray[np.float32] = rgba[:, :, 3:4] / 255.0
  rgb: NDArray[np.float32] = (rgba[:, :, 0:3] * alpha + 255.0 * (1.0 - alpha)).astype(
    np.float32
  )

  gray: NDArray[np.float32] = (
    0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
  ).astype(np.float32)

  return gray.astype(np.uint8).reshape(784)
