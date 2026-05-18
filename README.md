# ft_linear_regression

A small linear regression project (single variable) to estimate a car price from its mileage.

## Main files

- `data.csv`: training dataset (mileage, price)
- `train.py`: trains the model and writes coefficients to `theta.json`
- `predict.py`: predicts a price from a mileage value
- `bonus_visualize.py`: graphical UI to visualize training (Tkinter)
- `regression.py`: utility functions (CSV reading, gradient descent, metrics)
- `theta.json`: learned coefficients (`theta0`, `theta1`)

## Requirements

- Python 3.10+
- Tkinter (only needed for `bonus_visualize.py`)

Check Python:

```bash
python3 --version
```

## Quick usage

From the project root:

### 1. Train the model

```bash
python3 train.py
```

What it does:

- reads `data.csv`
- trains with gradient descent
- saves `theta0` and `theta1` to `theta.json`
- prints metrics (MAE, MAPE, MSE, R²)

### 2. Predict a price

```bash
python3 predict.py 42000
```

Example with a custom theta file:

```bash
python3 predict.py 42000 --theta path/to/theta.json
```

## Interactive visualization

Run:

```bash
python3 bonus_visualize.py
```

Features:

- iteration navigation (`Prev`, `Next`, `Go`)
- autoplay (`Play`/`Pause`) with configurable speed
- learning rate updates
- add points by clicking the graph (current session)

## Troubleshooting

- `Error reading dataset...`: make sure `data.csv` exists and has 2 numeric columns.
- `Error loading theta values...`: run `train.py` to generate `theta.json`, or fix the `--theta` path.
- Tkinter error: install the Tk toolkit for your Python environment.
