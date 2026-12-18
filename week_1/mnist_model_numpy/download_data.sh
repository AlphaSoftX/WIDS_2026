#!/usr/bin/env bash

# exit on error
set -e 

# data directory
mkdir -p data_mnist && cd data_mnist

# database
BASE="https://storage.googleapis.com/cvdf-datasets/mnist/"

# downloading files
for file in \
  "train-images-idx3-ubyte.gz" \
  "train-labels-idx1-ubyte.gz" \
  "t10k-images-idx3-ubyte.gz" \
  "t10k-labels-idx1-ubyte.gz"
do
  curl -O "${BASE}${file}"
done

# decompress them
gunzip *.gz

# delete compressed files
rm -f *.gz