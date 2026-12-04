# Neural Networks from Scratch

Neural networks implemented in plain NumPy, with no deep learning frameworks. The point is to understand what the frameworks do: forward passes, backpropagation, optimizers and batching, all written by hand.

| Notebook | What it is | Status |
|---|---|---|
| `mlp.ipynb` | Multi-layer perceptron trained on MNIST digits | Complete, about 97% test accuracy |
| `rnn.ipynb` | Recurrent network (RNN cell and many-to-many network) | Work in progress: forward pass done, backward pass being fixed |

## MLP on MNIST

![Training curve](training_curve.png)

Training loss falls from about 0.36 after the first epoch to about 0.02 after ten, while test accuracy rises from about 95% to about 97%.

### Architecture

```
784 (pixels) → Dense 120 (ReLU) → Dense 64 (ReLU) → Dense 24 (ReLU) → Dense 10 (softmax)
```

### What is implemented

- **Layers and activations:** a `Dense` layer with He initialization, ReLU, softmax and tanh
- **Loss:** categorical cross-entropy, with the combined softmax and cross-entropy gradient (`y_pred - y_true`)
- **Optimizers:** Adam (with bias correction) and plain gradient descent
- **Batching:** a custom `Generator` with shuffling, seeding, and optional remainder dropping or padding
- **Training loop:** per-epoch loss and test accuracy tracking, plus optional early stopping

### Training setup

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 0.002 |
| Batch size | 256 |
| Epochs | 10 |
| Input scaling | pixel values divided by 255 |

## RNN (work in progress)

`rnn.ipynb` builds a vanilla RNN from the same components:

- `RNN` cell: parameter initialization, a single-timestep forward pass (hidden state plus softmax output), and Adam state
- `RNNNetwork`: unrolls the cell over `Tx` input steps and returns outputs for the last `Ty` steps (`Ty <= Tx`), which supports many-to-many and many-to-one setups
- Gradient clipping across the unrolled backward pass

The backward pass through time is still being debugged, so the RNN is not trained or evaluated yet.

## Getting started

1. Clone or download this repository.
2. Install the dependencies (Python 3.10 was used):

```bash
pip install numpy pandas matplotlib jupyter
```

3. Download MNIST in CSV format (a label in the first column, then 784 pixel columns) and place the files at:

```
data/mnist/mnist_train.csv
data/mnist/mnist_test.csv
```

4. Open `mlp.ipynb` and run the cells in order. The last cell trains the model and saves `training_curve.png`.

## Project structure

```
├── mlp.ipynb          # MLP from scratch, trained on MNIST
├── rnn.ipynb          # RNN from scratch (in progress)
├── training_curve.png # loss and accuracy from the MLP run
└── README.md
```

## Notes and limitations

- Early stopping in the MLP monitors test accuracy. A separate validation split would be the cleaner setup, and the reported accuracy is slightly optimistic as a result.
- The MLP uses ReLU hidden layers and a softmax output only. There is no dropout, regularization or learning-rate schedule.
- The code runs on the CPU with NumPy, so it is built for clarity, not speed.

## Roadmap

- Finish and verify the RNN backward pass (with a numerical gradient check)
- Train the RNN on a small sequence task
- Add an LSTM or GRU cell
- Add a validation split and L2 regularization to the MLP

## License

MIT
