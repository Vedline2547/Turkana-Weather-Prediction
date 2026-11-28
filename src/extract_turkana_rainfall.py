
import xarray as xr
import geopandas as gpd
import numpy as np
import rioxarray

# Load rainfall dataset
ds = xr.open_dataset("data/raw/chirps_turkana_region_updated.nc")
rainfall = ds["precip"]

# Load Turkana county boundary
counties = gpd.read_file("data/raw/kenya_counties.geojson")
turkana = counties[counties["shapeName"] == "Turkana"].to_crs("EPSG:4326")

# Configure spatial dimensions and CRS
rainfall = rainfall.rio.set_spatial_dims(
    x_dim="lon",
    y_dim="lat"
)
rainfall = rainfall.rio.write_crs("EPSG:4326")

# Clip rainfall data to Turkana
clipped = rainfall.rio.clip(
    turkana.geometry,
    turkana.crs,
    drop=True
)

# Calculate area-weighted county mean rainfall
weights = np.cos(np.deg2rad(clipped["lat"]))
county_rainfall = clipped.weighted(weights).mean(
    dim=("lat", "lon")
)

# Save monthly rainfall series
output = county_rainfall.to_dataframe(name="rainfall_mm").reset_index()
output = output[["time", "rainfall_mm"]]
output.to_csv(
    "data/processed/turkana_monthly_rainfall.csv",
    index=False
)

print("Extraction complete!")
print(output.head())
print("\nTotal observations:", len(output))
print("\nRainfall summary:")
print(output["rainfall_mm"].describe())

ds.close()
