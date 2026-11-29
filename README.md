# Basic Deep Learning Fashion-MNIST

From-scratch NumPy **CNN** for Fashion-MNIST clothing classification, plus Black, Ruff, and MyPy for code quality.

## Architecture

Channels-first input shape: `(N, 1, 28, 28)`.

| Stage | Layer | Details |
|---|---|---|
| 1 | Conv2D + ReLU | 1 → 32 filters, kernel 3×3, padding 1 (keeps 28×28) |
| 2 | MaxPool2D | 2×2, stride 2 → 14×14 |
| 3 | Conv2D + ReLU | 32 → 128 filters, kernel 3×3, padding 1 (keeps 14×14) |
| 4 | MaxPool2D | 2×2, stride 2 → 7×7 |
| 5 | Flatten | 128 × 7 × 7 = 6272 features |
| 6 | Dense + ReLU + Dropout | 6272 → 1024, dropout 0.2 |
| 7 | Dense + Softmax | 1024 → 10 class probabilities |

Loss is cross-entropy. Optimizer is SGD with momentum and L2 weight decay on weights only. During training the best test accuracy is checkpointed to a temporary `models/fashion_mnist_cnn_best.npz`; at the end that checkpoint is restored into `models/fashion_mnist_cnn.npz` and the temporary file is deleted, so the only saved artifact is the best epoch (not necessarily the last).

## Results

Training loss is mean batch cross-entropy over the epoch. Prior completed runs in `log/fashion_mnist-training.log`: **92.53%** (32/64 + dense 512, mild aug, 16 epochs) and **91.92%** (same arch, rich aug, 32 epochs). Latest completed run uses **32/128** convs, dense **1024**, **no augmentation**, **32** epochs and reaches **93.06%** best.

| Metric | Value |
|---|---|
| Test accuracy (saved model, dense-512 mild-aug 16-epoch run) | **92.53%** (epoch 16) |
| Test accuracy (saved model, dense-512 rich-aug 32-epoch run) | **91.92%** (epoch 28) |
| Test accuracy (saved model, conv-128+dense-1024 no-aug 32-epoch run) | **93.06%** (epoch 26) |
| Final-epoch accuracy (same run) | **92.88%** (epoch 32) |
| Epochs (default) | 32 |
| Wall time (CPU, no-aug conv-128+dense-1024 32-epoch run) | ~15.46 hours (55641.04s) |

**How to read these numbers:** report the **saved** test accuracy in `models/fashion_mnist_cnn.npz` (best epoch after the upgraded trainer).

## Tooling

This boilerplate uses the following tools to maintain code quality:

### Black

[Black](https://github.com/psf/black) is the uncompromising Python code formatter. It enforces a strict and consistent code style, which helps to eliminate debates over formatting and makes code review faster. By using Black, you ensure that the code looks the same regardless of who wrote it.

### Ruff

[Ruff](https://github.com/astral-sh/ruff) is an extremely fast Python linter, written in Rust. It can check for a wide range of errors and style issues, from simple syntax mistakes to complex bugs. It also includes a code formatter. In this boilerplate, it is used for linting and fixing common issues automatically.

### MyPy

[MyPy](http://mypy-lang.org/) is a static type checker for Python. It helps you write cleaner, more robust code by adding type hints to your functions and variables. MyPy can catch type-related errors before you even run your code, which can save you a lot of time debugging.

## Automation

This project uses `make` and `invoke` to automate common development tasks.

### Makefile

A `Makefile` is included to provide a simple and familiar interface for common commands. You can see the available commands by running `make help`.

### Invoke & tasks.py

[Invoke](https://www.pyinvoke.org/) is a Python task execution tool. The `tasks.py` file defines a set of tasks that can be run from the command line. This allows for more complex logic than a `Makefile` and is written in Python. You can see the available tasks by running `invoke --list`.

## Train the neural network

Install dependencies first (`invoke install` or `make install`). Run every command from the project root. The package lives under `src/`, so Python needs `PYTHONPATH=src` (the Invoke and Make targets set this for you).

All of the commands below run `python -m fashion_mnistnn`, which calls `train_fashion_mnist()` with these defaults:

- 32 epochs
- batch size 64
- learning rate 0.01 (decayed by 0.97 after each epoch, floor `1e-4`)
- SGD momentum 0.9
- L2 weight decay `1e-4` (weights only)
- dropout `0.2` on the dense hidden layer (`6272 → 1024`)
- no train-time augmentation (normalized batches only; shift/rotate/flip helpers remain in `utils/images.py` but are unused)
- best-epoch checkpointing via temporary `models/fashion_mnist_cnn_best.npz`, then copy into `models/fashion_mnist_cnn.npz` and delete the temp file
- pixel values scaled to `[-0.5, 0.5]`, input shape `(N, 1, 28, 28)`
- sample plots enabled (`visualize=True`)

Training progress is written to `log/fashion_mnist-training.log`.

After a successful training run, the best-epoch weights are saved to `models/fashion_mnist_cnn.npz` (Conv and Dense layers only) and can be committed with the repo. On the next `make train` / `invoke train`, if that file exists the network loads it, reports test accuracy, and skips training. Delete `models/fashion_mnist_cnn.npz`, or call `train_fashion_mnist(force_retrain=True)`, to force a full retrain.

### Invoke

Works the same in bash, PowerShell, and cmd:

```text
invoke train
```

### Make

Use this in bash, Git Bash, or WSL. The Makefile uses Unix `PYTHONPATH=src python -m fashion_mnistnn`, so it is not for stock Windows cmd or PowerShell unless `make` is installed.

```bash
make train
```

### Python interpreter

Set `PYTHONPATH` in the current shell, then run the module.

bash, Git Bash, or WSL:

```bash
export PYTHONPATH=src
python -m fashion_mnistnn
```

PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m fashion_mnistnn
```

cmd:

```bat
set PYTHONPATH=src
python -m fashion_mnistnn
```

To train without plot windows, set `PYTHONPATH` as above, then:

```text
python -c "from fashion_mnistnn.train_fashion_mnist import train_fashion_mnist; train_fashion_mnist(visualize=False)"
```

To force a full retrain even when `models/fashion_mnist_cnn.npz` already exists:

```text
python -c "from fashion_mnistnn.train_fashion_mnist import train_fashion_mnist; train_fashion_mnist(visualize=False, force_retrain=True)"
```

## Available Commands

You can use either `make` or `invoke` to run the following commands:

| Command | Makefile | Invoke | Description |
|---|---|---|---|
| **Train Network** | `make train` | `invoke train` | Trains the Fashion-MNIST network (`python -m fashion_mnistnn`). |
| **Format Code** | `make format` | `invoke format` | Formats the code using Black. |
| **Check Formatting** | `make format-check` | `invoke format-check` | Checks if the code is formatted correctly without making changes. |
| **Lint Code** | `make lint` | `invoke lint` | Lints the code with Ruff to find potential issues. |
| **Lint and Fix** | `make lint-fix` | `invoke lint-fix` | Lints the code with Ruff and automatically fixes any issues it can. |
| **Type Check** | `make typecheck` | `invoke typecheck` | Runs MyPy to check for type errors. |
| **Quality Assurance** | `make qa` | `invoke qa` | Runs all the quality checks: format, lint-fix, and typecheck. |
| **Install Dependencies**| `make install` | `invoke install` | Installs the required Python packages from `requirements.txt`. |
| **Clean Project** | `make clean` | `invoke clean` | Removes cache directories and temporary files. |
| **Help** | `make help` | `invoke help` | Shows the list of available commands. |
