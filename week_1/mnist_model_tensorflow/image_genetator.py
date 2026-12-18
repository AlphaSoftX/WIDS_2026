import random
from pathlib import Path

from converter import mnist_to_png
from tensorflow import keras

img_dir_path = Path("images")
img_dir_path.mkdir(parents=True, exist_ok=True)

(_X_train, _y_train), (mnist_data, _y_test) = keras.datasets.mnist.load_data()

num_images = 2_000
indices = random.sample(range(len(mnist_data)), num_images)

for i, idx in enumerate(indices):
  mnist_to_png(mnist_data[idx], img_dir_path / f"{i + 1}.png")
