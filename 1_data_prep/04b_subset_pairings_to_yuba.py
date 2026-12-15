"""
Subset the ground plot / drone mission pairings produced by 04_pair_drone_with_ground.py to the plots
that fall in the North Yuba area (north_yuba_area.kml).

A plot is kept if any part of it intersects the North Yuba boundary. The number of plots that only
partly overlap the boundary is printed, so you can see whether that choice matters.
"""

import geopandas as gpd
import pandas as pd

import _bootstrap
from configs.path_config import path_config

# Meters-based CRS used for spatial operations (same as 04_pair_drone_with_ground.py)
METRIC_CRS = 32610


def subset_matches_to_area(matches_df, plots_gdf, area_gdf):
    """
    Keep only the matches whose ground plot intersects the given area.

    Args:
        matches_df (pd.DataFrame): Output of 04_pair_drone_with_ground.py, with a plot_id column
        plots_gdf (gpd.GeoDataFrame): Ground reference plots, with plot_id and geometry
        area_gdf (gpd.GeoDataFrame): Polygon(s) defining the area of interest

    Returns:
        pd.DataFrame: The subset of matches_df whose plots intersect the area
    """
    area = area_gdf.to_crs(METRIC_CRS).union_all()
    plots_gdf = plots_gdf.to_crs(METRIC_CRS)

    # Only consider plots that appear in the matches
    matched_plots = plots_gdf[plots_gdf["plot_id"].isin(matches_df["plot_id"])]

    intersects = matched_plots.intersects(area)
    within = matched_plots.within(area)
    plot_ids_in_area = set(matched_plots.loc[intersects, "plot_id"])

    print(f"Matched plots: {matched_plots['plot_id'].nunique()}")
    print(f"Matched plots in the North Yuba area: {len(plot_ids_in_area)}")
    print(f"  of which only partly inside the boundary: {(intersects & ~within).sum()}")

    return matches_df[matches_df["plot_id"].isin(plot_ids_in_area)].reset_index(
        drop=True
    )


if __name__ == "__main__":
    # plot_id is a zero-padded string (e.g. "0070"); read it as text so it matches the plots file
    matches_df = pd.read_csv(
        path_config.ground_plot_drone_mission_matches_file,
        index_col=0,
        dtype={"plot_id": str},
    )
    plots_gdf = gpd.read_file(path_config.ground_reference_plots_file)
    area_gdf = gpd.read_file(path_config.north_yuba_area_file)

    yuba_matches_df = subset_matches_to_area(matches_df, plots_gdf, area_gdf)
    print(
        f"Matches (plot / drone pair rows) in the North Yuba area: {len(yuba_matches_df)}"
    )

    yuba_matches_df.to_csv(path_config.yuba_ground_plot_drone_mission_matches_file)
