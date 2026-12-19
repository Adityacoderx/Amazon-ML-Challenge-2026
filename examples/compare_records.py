"""Run the submission's name and address normalisers on synthetic fixtures.

Usage from the repository root: python3 examples/compare_records.py
Only anyascii is needed. This example stops before model inference.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from normalize import norm_address, norm_name  # noqa: E402


def main():
    records = [
        (">> Metropo1itan Dental P.C.", "414 SIXTH Avenue, Austin, Texas 78701"),
        ("Metropolitan Dental LLC", "6th Ave 414 Austin TX 0078701"),
        ("Metropolitan Dental LLC", "6th Ave 415 Austin TX 0078701"),
    ]
    for label, (name, address) in zip("ABC", records):
        full, core = norm_name(name)
        _, numbers = norm_address(address, "US")
        print(f"{label}  {core:<22}  {', '.join(numbers):<19}  {full}")
    print("\nA and B share the same core name and address numbers.")
    print("C has a different house number. The model must weigh that conflict.")


if __name__ == "__main__":
    main()
