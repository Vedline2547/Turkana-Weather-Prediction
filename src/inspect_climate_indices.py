
import pandas as pd

files = {
    "ONI": "data/raw/climate_indices/oni.txt",
    "DMI": "data/raw/climate_indices/dmi.csv"
}

for name, path in files.items():
    print(f"\n{'='*50}")
    print(f"{name} DATA")
    print("="*50)

    with open(path, "r", encoding="utf-8") as file:
        for _ in range(12):
            line = file.readline()
            if not line:
                break
            print(line.rstrip())
