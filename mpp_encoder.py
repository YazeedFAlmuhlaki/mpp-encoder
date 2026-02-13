"""
Multi-Point Proximity (MPP) Encoder


Author: Yazeed Almuhlaki

Derived from:
    "Multi-Point Proximity Encoding For Vector-Mode Geospatial Machine Learning"
    John Collins, Odyssey Geospatial LLC
    arXiv:2506.05016v1 [cs.LG], June 2025
    https://arxiv.org/abs/2506.05016

Description:
    Encodes any vector-mode geometry (Point, LineString, Polygon, Multi*)
    into a fixed-size numerical vector suitable for machine learning.
    The encoding is based on scaled distances from the geometry to a grid
    of reference points within a region of interest.

    Formula (Equation 5 from the paper):
        encoding[i] = exp( -distance(geometry, ref_point[i]) / s )

    Where:
        - distance() is the minimum Euclidean distance from ref point to
          the nearest point on or inside the geometry
        - s is a scaling factor (set equal to reference point spacing)

Requirements:
    - numpy
    - shapely
    - geopandas (optional, only for encode_gdf)

Usage:
    >>> from mpp_encoder import MPPEncoder
    >>> encoder = MPPEncoder(bounds=(0, 0, 1000, 1000), spacing=100)
    >>> X = encoder.encode_gdf(gdf)
    >>> model.fit(X, y)

Important:
    - Your geometries MUST be in a projected CRS (meters), not EPSG:4326.
    - Use the SAME encoder (same bounds, spacing) for train and test data.
"""

import numpy as np
from shapely.geometry import Point


class MPPEncoder:
    """
    Multi-Point Proximity encoder for any geometry type.

    Parameters
    ----------
    bounds : tuple of (minx, miny, maxx, maxy)
        The geographic extent of the region of interest.
        Use gdf.total_bounds to get this from a GeoDataFrame.
        Must be in a projected CRS (meters).

    spacing : float, optional
        Distance between reference points in the same units as your CRS.
        Also used as the scaling factor s in the kernel function.
        If not provided, falls back to n_points or a default 10x10 grid.

    n_points : int, optional
        Approximate number of reference points per axis.
        Alternative to specifying spacing directly.
        spacing = (maxx - minx) / n_points.

    Attributes
    ----------
    ref_points : list of shapely.geometry.Point
        The reference points placed across the region.

    n_features : int
        Number of reference points = length of each encoding vector.

    spacing : float
        Distance between adjacent reference points.

    s : float
        Scaling factor for the kernel function (equal to spacing).

    Examples
    --------
    >>> encoder = MPPEncoder(bounds=(0, 0, 1000, 800), spacing=100)
    >>> encoder.n_features
    80
    >>> encoding = encoder.encode_one(some_polygon)
    >>> encoding.shape
    (80,)
    """

    def __init__(self, bounds, spacing=None, n_points=None):

        minx, miny, maxx, maxy = bounds

        # Resolve spacing from whichever parameter was provided
        if spacing is None and n_points is not None:
            spacing = (maxx - minx) / n_points
        elif spacing is None:
            spacing = (maxx - minx) / 10

        self.spacing = spacing
        self.s = spacing

        # Build reference point grid — centered in each cell
        xs = np.arange(minx + spacing / 2, maxx, spacing)
        ys = np.arange(miny + spacing / 2, maxy, spacing)
        self.ref_points = [Point(x, y) for y in ys for x in xs]
        self.n_features = len(self.ref_points)

        # Store grid dimensions for reference
        self.nx = len(xs)
        self.ny = len(ys)

    def encode_one(self, geom):
        """
        Encode a single geometry into a fixed-size vector.

        Parameters
        ----------
        geom : shapely geometry
            Any geometry type: Point, LineString, Polygon,
            MultiPoint, MultiLineString, MultiPolygon, GeometryCollection.

        Returns
        -------
        numpy.ndarray of shape (n_features,)
            Encoding values in range (0, 1].
            1.0 = reference point is inside or touching the geometry.
            ~0  = reference point is very far from the geometry.
        """
        distances = np.array([ref.distance(geom) for ref in self.ref_points])
        return np.exp(-distances / self.s)

    def encode_gdf(self, gdf):
        """
        Encode all geometries in a GeoDataFrame.

        Parameters
        ----------
        gdf : geopandas.GeoDataFrame
            Must have a geometry column. Must be in projected CRS.

        Returns
        -------
        numpy.ndarray of shape (n_geometries, n_features)
            Feature matrix ready for sklearn, xgboost, pytorch, etc.
        """
        return np.array([self.encode_one(geom) for geom in gdf.geometry])

    def encode_list(self, geom_list):
        """
        Encode a list of shapely geometries.

        Parameters
        ----------
        geom_list : list of shapely geometries

        Returns
        -------
        numpy.ndarray of shape (n_geometries, n_features)
        """
        return np.array([self.encode_one(g) for g in geom_list])

    def encode_pair(self, geom_a, geom_b):
        """
        Encode a pair of geometries for pairwise relationship prediction.
        Concatenates both encodings into a single vector.

        Parameters
        ----------
        geom_a : shapely geometry
        geom_b : shapely geometry

        Returns
        -------
        numpy.ndarray of shape (2 * n_features,)
        """
        enc_a = self.encode_one(geom_a)
        enc_b = self.encode_one(geom_b)
        return np.concatenate([enc_a, enc_b])

    def get_feature_names(self):
        """
        Get column names for the encoding features.
        Useful when building a DataFrame from the encoding.

        Returns
        -------
        list of str
            Names like ['mpp_R000', 'mpp_R001', ...]
        """
        return [f"mpp_R{i:03d}" for i in range(self.n_features)]

    def __repr__(self):
        return (
            f"MPPEncoder(grid={self.nx}x{self.ny}, "
            f"n_features={self.n_features}, "
            f"spacing={self.spacing})"
        )
