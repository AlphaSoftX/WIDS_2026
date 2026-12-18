import struct
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def load_mnist_images(path: Path | str) -> NDArray[np.uint8]:
    with open(path, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid image file magic number: {magic}")

        raw_bytes: bytes = f.read()

    images: NDArray[np.uint8] = np.frombuffer(raw_bytes, dtype=np.uint8)
    return images.reshape(num_images, rows * cols)

def load_mnist_labels(path: Path | str) -> NDArray[np.uint8]:
    with open(path, "rb") as f:
        magic, _num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid label file magic number: {magic}")

        raw_bytes: bytes = f.read()

    return np.frombuffer(raw_bytes, dtype=np.uint8)
