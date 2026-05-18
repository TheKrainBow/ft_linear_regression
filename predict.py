import argparse
import json
from pathlib import Path
from typing import Sequence, Tuple


def load_theta(theta_path: Path) -> Tuple[float, float]:
    """Read theta values from a JSON file."""
    with theta_path.open(encoding="utf-8") as handle:
        data = json.load(handle)

    try:
        theta0 = float(data.get("theta0", 0.0))
        theta1 = float(data.get("theta1", 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Theta values must be numeric") from exc

    return theta0, theta1


def estimatedPrice(theta0: float, theta1: float, mileage: float) -> float:
    return theta0 + (theta1 * mileage)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate the price for a mileage value using stored theta values",
    )
    parser.add_argument(
        "mileage",
        type=float,
        nargs="?",
        help="Mileage value to predict the price for",
    )
    parser.add_argument(
        "--theta",
        dest="theta_path",
        type=Path,
        default=Path("theta.json"),
        help="Path to the JSON file containing theta values",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    mileage = args.mileage

    if mileage is None:
        raw_value = input("Enter mileage: ").strip()
        try:
            mileage = float(raw_value)
        except ValueError:
            print("Invalid mileage: please enter a numeric value")
            return 1

    try:
        theta0, theta1 = load_theta(args.theta_path)
    except FileNotFoundError:
        theta0, theta1 = 0.0, 0.0
        print(
            f"Theta file '{args.theta_path}' not found. Using default values theta0=0 and theta1=0."
        )
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"Error loading theta values: {exc}")
        return 1

    price = estimatedPrice(theta0, theta1, mileage)
    print(f"Estimated price for mileage {mileage}: {price}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
