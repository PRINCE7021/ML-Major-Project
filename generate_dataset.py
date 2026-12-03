"""
Dataset Generator for Case Study No. 183: House Price Prediction System
Author: Prince Singh (GitHub: PRINCE7021)
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_housing_dataset(n_records: int = 950, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic urban residential housing dataset for Navi Mumbai nodes."""
    rng = np.random.default_rng(seed)

    locations = ["Kharghar", "Airoli", "Vashi", "Nerul", "Panvel", "Belapur"]
    location_probs = [0.22, 0.14, 0.18, 0.18, 0.16, 0.12]
    # Base rate per sq. ft. in INR Lakhs (e.g., 0.095 Lakhs = Rs. 9,500 / sq.ft.)
    location_rate_lakhs = {
        "Vashi": 0.135,
        "Nerul": 0.120,
        "Belapur": 0.115,
        "Kharghar": 0.098,
        "Airoli": 0.092,
        "Panvel": 0.072,
    }

    chosen_locations = rng.choice(locations, size=n_records, p=location_probs)
    area_sqft = rng.integers(450, 4501, size=n_records)

    # Bedrooms realistically scale with property area
    bedrooms = np.clip(
        np.round(area_sqft / 750 + rng.normal(0, 0.45, size=n_records)).astype(int),
        1,
        5,
    )
    # Bathrooms scale with bedrooms
    bathrooms = np.clip(
        bedrooms + rng.choice([-1, 0, 1], size=n_records, p=[0.15, 0.65, 0.20]),
        1,
        5,
    )
    property_age = rng.integers(0, 31, size=n_records)

    # Calculate realistic selling price in Lakhs
    base_price = np.array(
        [area * location_rate_lakhs[loc] for area, loc in zip(area_sqft, chosen_locations)]
    )
    room_premium = bedrooms * 4.5 + bathrooms * 2.5
    age_depreciation = property_age * 0.65
    noise = rng.normal(0, 6.5, size=n_records)

    selling_price_lakhs = np.round(
        np.maximum(18.0, base_price + room_premium - age_depreciation + noise), 2
    )

    df = pd.DataFrame(
        {
            "Area_SqFt": area_sqft,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms.astype(float),
            "Location": chosen_locations,
            "Property_Age_Years": property_age.astype(float),
            "Selling_Price_Lakhs": selling_price_lakhs,
        }
    )

    # Introduce ~2% intentional missing values in Property_Age_Years and Bathrooms
    n_missing = max(1, int(0.02 * n_records))
    missing_age_idx = rng.choice(n_records, size=n_missing, replace=False)
    missing_bath_idx = rng.choice(n_records, size=n_missing, replace=False)
    df.loc[missing_age_idx, "Property_Age_Years"] = np.nan
    df.loc[missing_bath_idx, "Bathrooms"] = np.nan

    return df


if __name__ == "__main__":
    output_path = Path(__file__).resolve().parent / "housing_data.csv"
    housing_df = generate_housing_dataset(n_records=950, seed=42)
    housing_df.to_csv(output_path, index=False)
    print(f"Generated {len(housing_df)} records at {output_path}")
    print("Missing values per column:\n", housing_df.isnull().sum())
