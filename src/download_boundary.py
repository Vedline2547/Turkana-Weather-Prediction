
import requests
import geopandas as gpd
from pathlib import Path

# geoBoundaries Kenya ADM1 API
api_url = "https://www.geoboundaries.org/api/current/gbOpen/KEN/ADM1/"

response = requests.get(api_url, timeout=30)
response.raise_for_status()

boundary_info = response.json()

# Get GeoJSON download URL
geojson_url = boundary_info["gjDownloadURL"]

# Download boundaries
output_dir = Path("data/raw")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "kenya_counties.geojson"

geojson_response = requests.get(geojson_url, timeout=60)
geojson_response.raise_for_status()

output_file.write_bytes(geojson_response.content)

# Inspect boundaries
counties = gpd.read_file(output_file)

print("\nCOUNTIES DOWNLOADED:")
print(counties.columns.tolist())

print("\nNUMBER OF COUNTIES:", len(counties))

print("\nCOUNTY NAMES:")
print(counties["shapeName"].sort_values().to_list())

# Select Turkana
turkana = counties[counties["shapeName"] == "Turkana"]

print("\nTURKANA BOUNDARY:")
print(turkana)
print("\nTURKANA BOUNDS:")
print(turkana.total_bounds)
