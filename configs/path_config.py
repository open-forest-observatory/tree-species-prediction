import argparse
from dataclasses import dataclass, fields
from pathlib import Path
from typing import get_type_hints

from utils.config_utils import parse_config_args


@dataclass
class PathConfig:
    # NOTE: When adding config attrs, ensure type hinting is used as shown below
    # Locations of installed dependencies
    automate_metashape_path: Path = Path("/ofo-share/repos/david/automate-metashape")
    metashape_python_path: Path = Path("/home/exouser/miniconda3/envs/meta/bin/python")

    # This path can edited if working with a copy of the data
    data_root_folder: Path = Path("/ofo-share/project-data/species-prediction-project")

    # Inputs
    # TODO this could be updated to be within the DATA_ROOT_FOLDER tree
    imagery_datasets_folder: Path = Path(
        "/ofo-share/catalog-data-prep/01_raw-imagery-ingestion/2_sorted"
    )

    # TODO consider renaming this to "inputs" if we want to be consistent with the NRS project
    raw_folder: Path = Path(data_root_folder, "raw")
    ground_reference_folder: Path = Path(raw_folder, "ground-reference")

    ground_reference_plots_file: Path = Path(
        ground_reference_folder, "ofo_ground-reference_plots.gpkg"
    )
    ground_reference_trees_file: Path = Path(
        ground_reference_folder, "ofo_ground-reference_trees.gpkg"
    )

    # Curated high-nadir/low-oblique drone mission pairs ("composites"). One polygon per mission,
    # two missions per composite. Downloaded from
    # ofo-public/drone/mission-composites_01/selected-composites-polygons.gpkg
    selected_composites_file: Path = Path(
        raw_folder, "selected-composites-polygons.gpkg"
    )

    # Boundary of the North Yuba study area
    north_yuba_area_file: Path = Path(raw_folder, "north_yuba_area.kml")

    # Path to parent remote folder with all missions
    all_missions_remote_folder: str = "js2s3:ofo-public/drone/missions_01"

    # Remote folder with one subfolder per {hn}_{lo}_{plot} dataset. Each has a
    # {dataset}_matched-trees.gpkg with field trees matched to drone crowns and a
    # live/dead prediction per tree.
    training_data_remote_folder: str = "js2s3:ofo-public/drone/training-data_01"

    # Intermediate
    intermediate_data_folder: Path = Path(data_root_folder, "intermediate")
    overlapping_plots_file: Path = Path(
        intermediate_data_folder, "ground_plot_drone_mission_matches.csv"
    )
    photogrammetry_folder_argo: Path = Path("/ofo-share/argo-output/species_project")
    photogrammetry_folder: Path = Path(intermediate_data_folder, "photogrammetry")
    preprocessing_folder: Path = Path(intermediate_data_folder, "preprocessing")

    paired_image_sets_for_photogrammetry: Path = Path(
        "/ofo-share/argo-data/argo-input/datasets"
    )

    # This will be the path within the container
    argo_imagery_path: Path = Path("/data/argo-input/datasets")

    derived_metashape_configs_folder: Path = Path(
        "/ofo-share-2/argo-data/argo-input/configs"
    )

    # Inputs for first preprocessing step 01_get_mission_altitude.py
    mission_altitudes_folder: Path = Path(preprocessing_folder, "mission_altitudes")
    missions_outside_dtm_list: Path = Path(
        preprocessing_folder, "list_of_missions_outside_dtm.txt"
    )

    # Results of computing mission altitudes for individual plots
    drone_mission_altitudes_per_plot_file: Path = Path(
        intermediate_data_folder, "drone_mission_altitudes_per_plot.csv"
    )

    # Inputs for 07_pair_drone_with_ground.py
    drone_missions_with_alt_file: Path = Path(
        preprocessing_folder, "ofo-all-missions-metadata-with-altitude.gpkg"
    )

    all_missions_metadata_file = Path(
        "ofo-share/catalog-data-prep/01_raw-imagery-ingestion/metadata/3_final/ofo-all-missions-metadata.gpkg"
    )

    ground_plot_drone_mission_matches_file: Path = Path(
        intermediate_data_folder, "ground_plot_drone_mission_matches.csv"
    )
    # Subset of the matches above whose plots fall in the North Yuba area
    yuba_ground_plot_drone_mission_matches_file: Path = Path(
        intermediate_data_folder, "yuba_ground_plot_drone_mission_matches.csv"
    )

    # Local copy of the _matched-trees.gpkg files from training_data_remote_folder,
    # downloaded by 11b_download_matched_trees.py
    matched_trees_folder: Path = Path(intermediate_data_folder, "matched_trees")

    train_val_split_file = Path(intermediate_data_folder, "train_val_split_l2.csv")
    train_val_split_gpkg_file = Path(
        intermediate_data_folder, "train_val_split_vis_l2.gpkg"
    )

    # Inputs to 09_add_field_attributes_to_drone.py
    # The quality of the shift that was manually found
    shift_quality_file = Path(intermediate_data_folder, "shift_quality.csv")
    # Shift per dataset
    shift_per_dataset_file = Path(intermediate_data_folder, "shift_per_dataset.json")

    drone_images_root: Path = Path(
        "/ofo-share/catalog-data-prep/01_raw-imagery-ingestion/2_sorted"
    )
    chm_folder: Path = Path(intermediate_data_folder, "CHMs")
    tree_detections_folder: Path = Path(intermediate_data_folder, "detected_trees")
    shifted_field_trees_folder: Path = Path(
        intermediate_data_folder, "shifted_field_trees"
    )

    drone_crowns_with_field_attributes: Path = Path(
        intermediate_data_folder, "drone_crowns_with_field_attributes"
    )

    # Output of 10_determine_species_classes.py
    species_class_crosswalk_file: Path = Path(
        intermediate_data_folder, "species_class_crosswalk.csv"
    )

    # Output of 12_render_instance_ids.py
    rendered_instance_ids: Path = Path(
        intermediate_data_folder, "rendered_instance_ids/renders"
    )
    rendered_instance_ids_vis: Path = Path(
        intermediate_data_folder, "rendered_instance_ids/visualizations"
    )

    # output of 13_tree_crops.py
    # cropped trees using raw images and tif file masks of tree id labels (rendered_instance_ids_path)
    cropped_tree_training_images = intermediate_data_folder / "cropped_trees"

    # Live cropped trees after filtering out dead trees
    live_cropped_trees = intermediate_data_folder / "cropped_trees_live"

    # Trees cropped using orthomosaics
    cropped_ortho_trees = intermediate_data_folder / "cropped_ortho_trees"

    # Output of 14_prepare_mmpretrain_dataset.py
    mmpretrain_dataset_folder: Path = Path(
        intermediate_data_folder, "mmpretrain_dataset"
    )

    withheld_plots_file: Path = Path(raw_folder, "withheld_ground_plot_ids_v1.csv")

    # Folder to store model checkpoints and config files
    model_output_folder: Path = Path(data_root_folder, "models")

    dead_live_model_checkpoint: Path = Path(
        model_output_folder, "dead_live_classifier_model.pth"
    )
    dead_live_model_config: Path = Path(
        model_output_folder, "dead_live_classifier_config.py"
    )

    def __setattr__(self, name, value):
        """Type enforcement if config variables are overridden"""
        hints = get_type_hints(self.__class__)  # get types of class attributes
        if name in hints:
            expected = hints[name]  # get expected type of attr being assigned
            if not isinstance(
                value, expected
            ):  # if type assigning mismatches type of attr,
                try:
                    value = expected(value)  # try to typecast value to attr's type
                except Exception as e:
                    raise TypeError(
                        f"Cannot cast `{name}` to {expected.__name__!r}: {e}"
                    )
        super().__setattr__(name, value)  # if above checks pass, assign value to attr


path_config, path_args = parse_config_args(PathConfig)
