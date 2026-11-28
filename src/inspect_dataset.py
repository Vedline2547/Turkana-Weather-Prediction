
import xarray as xr

file_path = "data/raw/chirps_turkana_region_updated.nc"

ds = xr.open_dataset(file_path)

print(ds)
print("\nVariables:", list(ds.data_vars))
print("\nDimensions:", ds.dims)
print("\nTime range:")
print(ds.time.min().values)
print(ds.time.max().values)

print("\nRainfall summary:")
print(ds["precip"].min().values)
print(ds["precip"].max().values)
print(ds["precip"].mean().values)

ds.close()