# MPP Encoder

A Python implementation of **Multi-Point Proximity (MPP) encoding** for vector-mode geospatial machine learning.

MPP encoding converts any geometry (Point, LineString, Polygon, Multi\*) into a fixed-size numerical vector that can be used directly in machine learning models.

## The Problem

Machine learning models need fixed-size numerical inputs. But geospatial geometries have variable-length coordinate lists — a triangle has 3 points, a lake boundary might have 5,000. You can't build a feature matrix from rows of different lengths.

## The Solution

Scatter reference points across your study area. For each geometry, measure its distance to every reference point and apply an exponential kernel. The result is a fixed-length vector — one value per reference point — regardless of geometry complexity.

```
Any geometry  →  measure distances  →  apply kernel  →  fixed-size vector  →  any ML model
```

## Quick Start

```python
from mpp_encoder import MPPEncoder

# Your data must be in a projected CRS (meters), not lat/lon
gdf = gdf.to_crs(epsg=32637)

# Create encoder
encoder = MPPEncoder(bounds=gdf.total_bounds, spacing=100)

# Encode all geometries → feature matrix
X = encoder.encode_gdf(gdf)

# Use in any ML model
model.fit(X, y)
```

## Installation

No package installation needed. Just copy `mpp_encoder.py` into your project.

**Dependencies:**
- numpy
- shapely
- geopandas (optional, only for `encode_gdf`)

## Usage Examples

### Classification

```python
encoder = MPPEncoder(bounds=gdf.total_bounds, spacing=50)
X = encoder.encode_gdf(gdf)
y = gdf['land_use'].values

model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)
```

### Combine with existing features

```python
X_spatial = encoder.encode_gdf(gdf)
X_attrs = gdf[['population', 'income', 'elevation']].values
X = np.hstack([X_attrs, X_spatial])

model.fit(X, y)
```

### Predict pairwise relationships

```python
# Does polygon A intersect polygon B?
pair_vector = encoder.encode_pair(polygon_a, polygon_b)
# shape: (2 * n_features,)
```

### Unsupervised clustering

```python
from sklearn.cluster import DBSCAN

X = encoder.encode_gdf(gdf)
gdf['cluster'] = DBSCAN(eps=0.5).fit_predict(X)
```

## API

### `MPPEncoder(bounds, spacing=None, n_points=None)`

| Parameter | Type | Description |
|-----------|------|-------------|
| `bounds` | tuple | `(minx, miny, maxx, maxy)` — use `gdf.total_bounds` |
| `spacing` | float | Distance between reference points (meters if projected CRS) |
| `n_points` | int | Alternative: approximate ref points per axis |

### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `encode_one(geom)` | `(n_features,)` | Encode a single geometry |
| `encode_gdf(gdf)` | `(n_rows, n_features)` | Encode all geometries in a GeoDataFrame |
| `encode_list(geom_list)` | `(n_items, n_features)` | Encode a list of geometries |
| `encode_pair(geom_a, geom_b)` | `(2*n_features,)` | Encode a pair for relationship prediction |
| `get_feature_names()` | list of str | Column names like `['mpp_R000', 'mpp_R001', ...]` |

## Choosing Spacing

| Grid | Features | Best For |
|------|----------|----------|
| 4×4 | 16 | Speed, rough patterns, large regions |
| 8×8 | 64 | Best balance for most projects |
| 16×16 | 256 | Fine spatial detail, small regions |

Rule of thumb: set spacing to roughly the size of your smallest meaningful features.

## Important Notes

1. **Always use a projected CRS** (meters). EPSG:4326 (lat/lon) will not work — distances in degrees are meaningless.

2. **Same encoder for train and test.** Use identical bounds and spacing. Otherwise column meanings won't match.

3. **Bounds must cover all data.** Geometries outside the bounds get near-zero encodings and become indistinguishable.

## How It Works

The encoding formula (Equation 5 from the paper):

```
encoding[i] = exp( -distance(geometry, ref_point[i]) / s )
```

- `distance()` = minimum Euclidean distance from ref point to nearest part of the geometry (shapely's `.distance()`)
- `s` = scaling factor, set equal to reference point spacing
- Output range: (0, 1] where 1.0 = inside/touching, ~0 = far away

The paper proves this encoding captures geometric properties (area, length, orientation, complexity) and pairwise relationships (intersects, contains, borders) with high fidelity.

## Citation

This implementation is based on:

```bibtex
@article{collins2025mpp,
  title={Multi-Point Proximity Encoding For Vector-Mode Geospatial Machine Learning},
  author={Collins, John},
  journal={arXiv preprint arXiv:2506.05016},
  year={2025}
}
```

## Author

Yazeed Almuhlaki

## License

MIT
