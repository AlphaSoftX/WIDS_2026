import random
from pathlib import Path

from converter import mnist_to_png
from loader import load_mnist_images

img_dir_path = Path("images")
img_dir_path.mkdir(parents=True ,exist_ok=True)

mnist_data_path = Path("data_mnist/t10k-images-idx3-ubyte")
mnist_data = load_mnist_images(mnist_data_path)

num_images = 2_000
indices = random.sample(range(len(mnist_data)), num_images)

for i, idx in enumerate(indices):
  mnist_to_png(mnist_data[idx], img_dir_path / f"{i+1}.png")
