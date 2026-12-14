"""
Download the _matched-trees.gpkg file of every dataset in training_data_remote_folder.

Only the gpkgs are copied (not the image chips). The remote folder structure is kept:
    matched_trees_folder/{hn}_{lo}_{plot}/{hn}_{lo}_{plot}_matched-trees.gpkg
"""

import subprocess

import _bootstrap
from configs.path_config import path_config

if __name__ == "__main__":
    path_config.matched_trees_folder.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "rclone",
            "copy",
            path_config.training_data_remote_folder,
            str(path_config.matched_trees_folder),
            "--include",
            "*_matched-trees.gpkg",
        ],
        check=True,
    )

    gpkgs = sorted(path_config.matched_trees_folder.glob("*/*_matched-trees.gpkg"))
    print(f"{len(gpkgs)} matched-trees files in {path_config.matched_trees_folder}")
