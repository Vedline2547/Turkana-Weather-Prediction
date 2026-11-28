
import xarray as xr

file_path = "data/raw/chirps_turkana_region.nc"

ds = xr.open_dataset(file_path)

print("\nNew dataset")
print(ds)

print("\nGeoghraphical coverage")

print(f"Longitude: {float(ds.lon.min()):.4f} to {float(ds.lon.max()):.4f}")
print(f"Latitude: {float(ds.lat.min()):.4f} to {float(ds.lat.max()):.4f}")

print("\nTime coverage")

print(f"Start: {str(ds.time.min().values)[:10]}")
print(f"End: {str(ds.time.max().values)[:10]}")
print(f"Observations: {ds.sizes['time']}")

ds.close()
