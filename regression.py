from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


def read_dataset(dataset_path: Path) -> List[Tuple[float, float]]:
    """Load the mileage/price dataset from a CSV file."""
    rows: List[Tuple[float, float]] = []

    with dataset_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError("Dataset is missing header row")

        mileage_key, price_key = reader.fieldnames[:2]
        for row in reader:
            if row is None:
                continue
            try:
                mileage = float(row[mileage_key])
                price = float(row[price_key])
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(
                    f"Invalid numeric data at CSV line {reader.line_num}"
                ) from exc
            rows.append((mileage, price))

    if not rows:
        raise ValueError("Dataset is empty")

    return rows


def write_theta(theta_path: Path, theta0: float, theta1: float) -> None:
    payload = {"theta0": theta0, "theta1": theta1}
    with theta_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def estimated_price(mileage: float, theta0: float, theta1: float) -> float:
    return theta0 + (theta1 * mileage)


def normalize_dataset(
    data: Sequence[Tuple[float, float]]
) -> Tuple[List[Tuple[float, float]], float, float]:
    max_mileage = max(mileage for mileage, _ in data)
    max_price = max(price for _, price in data)

    if max_mileage == 0 or max_price == 0:
        raise ValueError("Cannot normalize dataset with zero max values")

    normalized = [
        (mileage / max_mileage, price / max_price) for mileage, price in data
    ]
    return normalized, max_mileage, max_price


def gradient_descent(
    data: Sequence[Tuple[float, float]],
    learning_rate: float,
    iterations: int,
    initial_theta: Tuple[float, float] | None = None,
) -> Tuple[float, float]:
    theta0, theta1 = initial_theta if initial_theta is not None else (0.0, 0.0)
    m = float(len(data))

    for _ in range(max(iterations, 0)):
        error_sum = 0.0
        error_sum_weighted = 0.0

        for mileage, price in data:
            prediction = estimated_price(mileage, theta0, theta1)
            difference = prediction - price
            error_sum += difference
            error_sum_weighted += difference * mileage

        tmp_theta0 = learning_rate * (error_sum / m)
        tmp_theta1 = learning_rate * (error_sum_weighted / m)

        theta0 -= tmp_theta0
        theta1 -= tmp_theta1

    return theta0, theta1


def rescale_thetas(
    theta0_norm: float, theta1_norm: float, max_mileage: float, max_price: float
) -> Tuple[float, float]:
    theta0 = theta0_norm * max_price
    theta1 = (max_price / max_mileage) * theta1_norm
    return theta0, theta1


def compute_metrics(
    data: Sequence[Tuple[float, float]], theta0: float, theta1: float
) -> Tuple[float, float, float, float]:
    """Return MAE, MSE, R^2 score, and MAPE (%) excluding zero actual prices."""
    if not data:
        raise ValueError("Cannot compute metrics on empty data")

    mae = 0.0
    mse = 0.0
    ape_sum = 0.0
    ape_count = 0
    total_variance = 0.0
    mean_price = sum(price for _, price in data) / len(data)

    for mileage, price in data:
        prediction = estimated_price(mileage, theta0, theta1)
        error = prediction - price
        mae += abs(error)
        mse += error * error
        if price != 0.0:
            ape_sum += abs(error / price)
            ape_count += 1
        total_variance += (price - mean_price) ** 2

    mae /= len(data)
    mse /= len(data)
    r2 = 1.0 - (mse * len(data)) / total_variance if total_variance else 0.0
    mape = (ape_sum / ape_count) * 100.0 if ape_count > 0 else 0.0
    return mae, mse, r2, mape
