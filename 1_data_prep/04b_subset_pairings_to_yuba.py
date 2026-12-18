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


if __name__ == "__main__":
    # plot_id is a zero-padded string (e.g. "0070"); read it as text so it matches the plots file
    matches_df = pd.read_csv(
        path_config.ground_plot_drone_mission_matches_file,
        index_col=0,
        dtype={"plot_id": str},
    )
    plots_gdf = gpd.read_file(path_config.ground_reference_plots_file).to_crs(
        METRIC_CRS
    )
    area = (
        gpd.read_file(path_config.north_yuba_area_file).to_crs(METRIC_CRS).union_all()
    )

    # Only consider plots that appear in the matches
    matched_plots = plots_gdf[plots_gdf["plot_id"].isin(matches_df["plot_id"])]

    intersects = matched_plots.intersects(area)
    within = matched_plots.within(area)
    plot_ids_in_area = set(matched_plots.loc[intersects, "plot_id"])

    print(f"Matched plots: {matched_plots['plot_id'].nunique()}")
    print(f"Matched plots in the North Yuba area: {len(plot_ids_in_area)}")
    print(f"  of which only partly inside the boundary: {(intersects & ~within).sum()}")

    yuba_matches_df = matches_df[
        matches_df["plot_id"].isin(plot_ids_in_area)
    ].reset_index(drop=True)
    print(
        f"Matches (plot / drone pair rows) in the North Yuba area: {len(yuba_matches_df)}"
    )

    yuba_matches_df.to_csv(path_config.yuba_ground_plot_drone_mission_matches_file)
