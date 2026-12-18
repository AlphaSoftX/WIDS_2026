"""Generate linearly separable perceptron data and save it to data.csv."""

import numpy as np

# knobs
w1 = 1
w2 = 0.66
b = -1
noise = 0.5
n = 500

rng = np.random.default_rng(47)
X = rng.uniform(-5.5, 5.5, size=(n, 2))
y = (w1 * X[:, 0] + w2 * X[:, 1] + b > 0).astype(int)
X += noise * rng.standard_normal((n, 2))

np.savetxt(
  "data.csv",
  np.column_stack([X, y]),
  delimiter=",",
  header="x1,x2,y",
  comments="",
  fmt=["%.6f", "%.6f", "%d"],
)
print(f"saved {n} rows to data.csv")
