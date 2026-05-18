from pathlib import Path
from typing import Sequence, Tuple

from regression import (
    compute_metrics,
    estimated_price,
    gradient_descent,
    normalize_dataset,
    read_dataset,
    rescale_thetas,
    write_theta,
)

DATA_PATH = Path("data.csv")
THETA_PATH = Path("theta.json")
LEARNING_RATE = 0.1
ITERATIONS = 200000


def visualize(data: Sequence[Tuple[float, float]], theta0: float, theta1: float) -> None:
    print("Mileage | Actual | Predicted | Error")
    print("--------+--------+-----------+-------")
    sample = list(data)[:10]
    for mileage, price in sample:
        predicted = estimated_price(mileage, theta0, theta1)
        error = predicted - price
        print(f"{mileage:7.0f} | {price:6.0f} | {predicted:9.0f} | {error:6.0f}")


def main() -> int:
    try:
        data = read_dataset(DATA_PATH)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error reading dataset: {exc}")
        return 1

    try:
        normalized_data, max_mileage, max_price = normalize_dataset(data)
    except ValueError as exc:
        print(f"Training failed: {exc}")
        return 1

    theta0_norm, theta1_norm = gradient_descent(
        normalized_data, LEARNING_RATE, ITERATIONS
    )
    theta0, theta1 = rescale_thetas(theta0_norm, theta1_norm, max_mileage, max_price)

    mae, mse, r2, mape = compute_metrics(data, theta0, theta1)

    try:
        write_theta(THETA_PATH, theta0, theta1)
    except OSError as exc:
        print(f"Error writing theta file: {exc}")
        return 1

    print(f"Saved theta values to {THETA_PATH}")
    print(f"theta0={theta0}, theta1={theta1}")
    print(f"Mean absolute error: {mae:.2f}")
    print(f"Mean absolute percentage error: {mape:.2f}%")
    print(f"Mean squared error: {mse:.2f}")
    print(f"R^2 score: {r2:.4f}")
    visualize(data, theta0, theta1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
