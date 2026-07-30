r"""
Author: Connor Sullivan
Date: 2026.06.22
Revision: v6 - Added FLIP_MODE option ("max" vs "all_eligible") to cascade simulation
"""

import gc
import os
import numpy as np
import matplotlib.pyplot as plt

# from functools import partial
# import time
# import glob
# from concurrent.futures import ProcessPoolExecutor


# --------------------------
# ---- Adds all utils_paths to sys.path up to the defined level of the root_dir ----
def add_script_folders(script_paths, levels_up=2, verbose=False):
    import os
    import sys

    """
    Adds valid script folders (and their parent directories) to sys.path.
    Gracefully skips folders on missing drives or inaccessible paths.


    Parameters:
        script_paths (list of str): List of script/module folder paths.
        levels_up (int): Number of parent levels to include.
        verbose (bool): Print paths as they are added or skipped.
    """
    for original_path in script_paths:
        path = os.path.abspath(original_path)

        # Check if drive exists (for Windows)
        drive = os.path.splitdrive(path)[0]
        if drive and not os.path.exists(drive):
            if verbose:
                print(f"[SKIPPED] Drive not found: {drive} for path {path}")
            continue  # Skip this path and move on

        for _ in range(levels_up + 1):  # current path + parents
            if os.path.exists(path) and path not in sys.path:
                sys.path.append(path)
                if verbose:
                    print(f"[ADDED] {path}")
            path = os.path.dirname(path)


active_script_dirs = [
    r"C:\Users\sm70\Documents\mumax3\Mumax3_Superposition_Analysis\src\_mumax3",
    r"C:\Users\sm70\Documents\mumax3\Mumax3_Superposition_Analysis\src\_superposition",
]


# --------------------------
# ---- User Inputs ----
# --------------------------


# ---- Directory paths ----
data_directory = (
    r"C:\Users\sm70\Documents\mumax3\Mumax3_Superposition_Analysis\test_data"
)
npz_directory = os.path.join(data_directory, r"temp\npz")
os.makedirs(npz_directory, exist_ok=True)
output_dir = os.path.join(data_directory, r"mumax3_analysis_output")
os.makedirs(output_dir, exist_ok=True)


# ---- Mumax3 Simulation Inputs ----
cell_size_x = 1  # User input - absolute units (nm) for x
cell_size_y = 1  # User input - absolute units (nm) for y
sim_size_x = 3000  # User input - absolute units (nm) for simulation size in x
sim_size_y = 3000  # User input - absolute units (nm) for simulation size in y


# ---- Superposition Inputs ----
diameter_x_nm = 70  # Device length in nm
diameter_y_nm = 56  # Device width in nm
sublattice_spacing_x_nm = (
    125  # spacing of each device along x for each sublattice in nm
)
sublattice_spacing_y_nm = (
    125  # spacing of each device along y for each sublattice in nm
)
num_x, num_y = 6, 7  # number of devices in x and y directions
trans_x_nm, trans_y_nm = -62, 62  # translation offsets for the second sublattice in nm
sublattice_angles = [
    0,
    90,
]  # angles of the devices in each sublattice in degrees relative to the starting device angle (device_angle). This means that the first sublattice will have devices oriented at (device_angle - 45) degrees and the second sublattice will have devices oriented at (device_angle + 45) degrees. This allows for the creation of a superposition of two sublattices with different orientations, which can be useful for studying complex magnetic interactions and configurations in artificial spin ice systems.
Ms = 800e3  # Saturation magnetization in A/m, used to set any values below 0 to NaN to avoid issues with arctan2 when calculating angles from the combined fields
fields_to_compose = [
    "m_full_x",
    "m_full_y",
    "B_demag_x",
    "B_demag_y",
]  # List of fields to compose on the canvas based on the geometry of the devices in the array
component_type = ["masked"]  # set to original to get original field values.
plane = None


# ---- Conditional Inputs ----
use_cached_npz = False  # Set to True to skip CSV to NPZ conversion if NPZ files already exist (Default False)
plot_spatial_maps = True  # Set to True to plot spatial maps over time
plot_spatial_limiter = None  # Limit number of spatial map frames to plot for testing (set to None to plot all frames)


# ---- Masking Inputs ----
mask_mode = "none"  # Set to "file" to use a specific NPZ file as a mask for region extraction, "ellipse" to use an elliptical mask based on device size, or None for no mask
if mask_mode == "file":
    mask_file_path = os.path.join(
        npz_directory, "m_full_npz_cache", "m_full000000.npz"
    )  # NPZ file to use as mask for region extraction (pointiness masking)
    mask_prefix = "m_full"  # Prefix for mask files (should match the prefix used in process_all_csv_files for the NPZ files)


# ---- Calculated Inputs (Requires User Confirmation) ----
centers = [
    (
        np.int64((sim_size_x / cell_size_x) / 2),
        np.int64((sim_size_y / cell_size_y) / 2),
    ),  # center device
]
region_keys = [
    f"center_{cx}_{cy}" for cx, cy in centers
]  # Generate region keys based on centers, don't edit unless you know what you are doing...
region_titles = {
    **{
        f"center_{centers[i][0]}_{centers[i][1]}": f"Region {i+1}: Center ({centers[i][0]*cell_size_x} nm, {centers[i][1]*cell_size_y} nm)"
        for i in range(len(centers))
    }  # Custom titles for each region based on centers
}
sizes = [
    (
        np.int64(sim_size_x / cell_size_x),
        np.int64(sim_size_y / cell_size_y),
    ),  # entire simulation area
]
suptitle_simple = "Superposition of m_full and B_demag Fields for ASI Geometry"  # Simple suptitle for all plots
# --------------------------
# ---- End of User Inputs ----
# --------------------------


if __name__ == "__main__":
    from functools import partial
    import numpy as np
    from collections import defaultdict

    # ---- Add script directories to sys.path again due to multiprocessing ----
    add_script_folders(active_script_dirs, levels_up=2, verbose=True)
    # ----- Importing custom modules -----
    # Mumax3 data processing and analysis utilities
    from mumax3_parent_utilities import (
        validate_field_processors,
        convert_npz_per_dataset,
        region_processor,
        compute_regions,
        run_spatial_plots,
    )  # Load utility functions for NPZ caching and validation
    from mumax3_csv_stats import (
        compute_stats_for_all_timesteps_parallel,
    )  # Load function to compute statistics for all timesteps
    from mumax3_plot_calls_superpos import (
        build_plot_configs_Bdemag,
        build_plot_configs_mfull,
    )  # Load plot configurations for B_demag and m_full regions
    from mumax3_pipeline_utilities import (
        matrix_magnitude,
        matrix_component,
        compute_global_scalar_limits,
    )  # Load utility functions for matrix operations and scalar limit calculations

    # Superposition and ASI geometry utilities
    from geometry import (
        DeviceArray,
    )  # Import DeviceArray class to define ASI geometries resulting in a matrix of device positions, angle, and sublattice IDs
    from utilities_superposition import (
        move_and_reset_directory,
        save_device_array,
        save_geometry_to_temp,
        export_canvas_as_npz_frames,
        parse_key,
        save_canvas_struct,
        load_canvas_struct,
    )  # Import utilities for directory management and saving device array data
    from superposition_operations import (
        run_superposition_multiprocessing,
    )  # Import functions for spatial rotations, vector rotations, and field composition for superposition

    # --------------------------
    # ---- Process Pipeline ----
    # --------------------------

    # ------------------------------------------------------------------------------------------------------------
    # ---- STEP 1: npz conversion -----
    required_datasets = {
        field.rsplit("_", 1)[0] for field in fields_to_compose
    }  # Extract the unique calc prefixes
    confirmed_datasets, confirmed_datasets_metadata = convert_npz_per_dataset(
        data_directory,
        npz_directory,
        required_datasets,
        use_cached_npz,
        cell_size_x,
        cell_size_y,
    )
    # ------------------------------------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------------------------------------
    # ---- STEP 2: Region Processor ----
    npz_dir_processed = os.path.join(
        npz_directory, "extracted_regions"
    )  # Directory for extracted regions
    os.makedirs(
        npz_dir_processed, exist_ok=True
    )  # Generate directory if it doesn't exist
    regions = {}
    for dataset in confirmed_datasets:
        description = (
            confirmed_datasets_metadata[dataset]["description"]
            if dataset in confirmed_datasets_metadata
            else f"{dataset} regions"
        )
        input_args = {
            "npz_directory": npz_directory,
            "cell_size_x": cell_size_x,
            "cell_size_y": cell_size_y,
            "centers": centers,
            "sizes": sizes,
            "prefix": dataset,
            "mask_mode": mask_mode,
            "mask_file_path": (mask_file_path if mask_mode == "file" else None),
            "mask_prefix": (mask_prefix if mask_mode == "file" else None),
        }
        regions[dataset] = region_processor(
            output_path=os.path.join(
                npz_dir_processed, f"extracted_regions_{dataset}.npz"
            ),
            compute_fn=compute_regions(input_args),
            use_cached=use_cached_npz,
            description=description,
        )
    # ------------------------------------------------------------------------------------------------------------
    print("[INFO] Extracted regions for the following datasets:", list(regions.keys()))

    # ------------------------------------------------------------------------------------------------------------
    # ---- STEP 3: Extract Data ----
    field_data = {}

    frame_key = "0"  # use first frame

    for region_key in region_keys:
        print(f"[INFO] Extracting field data for region: {region_key}...")
        field_data[region_key] = {}

        for field_name in fields_to_compose:
            print(f"[INFO] Extracting field data for field: {field_name}...")

            dataset, component = field_name.rsplit("_", 1)

            print(f"[DEBUG] Dataset: {dataset}, Component: {component}")

            dataset_frames = regions.get(dataset)

            if dataset_frames is None:
                print(f"[WARNING] Dataset '{dataset}' not found.")
                continue

            frame_data = dataset_frames.get(frame_key)

            if frame_data is None:
                print(
                    f"[WARNING] Frame '{frame_key}' not found for dataset '{dataset}'."
                )
                continue

            region = frame_data.get(region_key)

            if region is None:
                print(f"[WARNING] Region '{region_key}' not found.")
                continue

            component_key = (
                f"masked_{component}" if "masked" in component_type else component
            )

            if component_key not in region:
                print(
                    f"[WARNING] Component '{component_key}' not found. "
                    f"Available: {list(region.keys())}"
                )
                continue

            modified_field_name = f"{field_name}_{component_type[0]}"

            field_data[region_key][modified_field_name] = region[component_key]

    print(
        "[INFO] Extracted field data for the following Centers:",
        list(field_data.keys()),
    )

    print(
        "[INFO] Extracted field data for the following Fields:",
        list(field_data[region_keys[0]].keys()) if region_keys else [],
    )
    # ------------------------------------------------------------------------------------------------------------

    # --------------------------
    # ---- Superposition Pipeline ----
    # --------------------------

    # ------------------------------------------------------------------------------------------------------------
    # ---- STEP 4: Geometry Processor ----
    # ---- Define the ASI Array Geometry----
    array = DeviceArray(
        device_length=diameter_x_nm,
        device_width=diameter_y_nm,
        nn_x=sublattice_spacing_x_nm,
        nn_y=sublattice_spacing_y_nm,
        device_rotations=sublattice_angles,
        sublattice_dims={0: (num_x, num_y), 1: (num_y, num_x)},
        translations={1: [trans_x_nm, trans_y_nm]},
    )  # Create an instance of the DeviceArray class to define the geometry of the ASI system

    # ---- Set magnetization field ----
    # Type 1
    # array.set_magnetization_pattern(mode="opposite", base_angle=180, sublattice=0) # x devices (sublattice 0)
    # array.set_magnetization_pattern(mode="opposite", base_angle=90, sublattice=1) # y devices (sublattice 1)

    # Type 4
    # array.set_magnetization_pattern(mode="opposite", base_angle=180, sublattice=0) # x devices (sublattice 0)
    # array.set_magnetization_pattern(mode="opposite", base_angle=270, sublattice=1) # y devices (sublattice 1)

    # Type 2
    # array.set_magnetization_pattern(
    #     mode="identical", base_angle=0, sublattice=0
    # )  # x devices (sublattice 0)
    # array.set_magnetization_pattern(
    #     mode="identical", base_angle=90, sublattice=1
    # )  # y devices (sublattice 1)

    # Type 2
    array.set_magnetization_pattern(
        mode="identical", base_angle=180, sublattice=0
    )  # x devices (sublattice 0)
    array.set_magnetization_pattern(
        mode="identical", base_angle=90, sublattice=1
    )  # y devices (sublattice 1)

    # ---- Save the geometry and magnetization pattern to a temporary directory for later use in region extraction and plotting ----
    array_mesh = (
        array.print_summary()
    )  # Print a summary of the array geometry and metadata
    device_centers = array_mesh[
        "device_centers"
    ]  # Convert device centers from meters to nanometers
    geometry_angles = array_mesh["device_angles"]  # Get geometry angles from geom
    magnetization_angles = array_mesh[
        "magnetization_angles"
    ]  # Get magnetization angles from
    # array.plot_layout() # Plot and show the layout of the devices (useful for learning the code) - does not save the plot
    save_dir_initial = os.path.join(
        output_dir, "geometry", "DeviceArray_Initial"
    )  # Define an output directory for saving
    os.makedirs(
        os.path.dirname(save_dir_initial), exist_ok=True
    )  # Generate output directory if it doesn't exist
    move_and_reset_directory(
        os.path.dirname(save_dir_initial)
    )  # Ensure the output directory is empty before saving new files
    save_geometry_to_temp(
        array, temp_dir=npz_directory, name=f"geom_{os.path.basename(save_dir_initial)}"
    )  # Save geometry files to a temporary directory
    save_device_array(
        device_array_obj=array,
        base_save_path=save_dir_initial,
        save_table_exts=["xlsx", "pdf"],
        save_plot_exts=["png", "pdf"],
    )  # Save the device array data in various formats (e.g., Excel, PDF, PNG) for documentation and analysis.
    # ------------------------------------------------------------------------------------------------------------

    # ------------------------------------------------------------------------------------------------------------
    # ---- STEP 5: Superposition AIO ----
    # ---- Data Structure for Superposition ----
    data_struct_all = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    # loop through each region
    for region_key, field_data_region in field_data.items():
        # loop through each field in the region and extract the base name and component
        for k, v in field_data_region.items():
            base, variant, comp = parse_key(k)
            data_struct_all[region_key][base][variant][comp] = v
    print(
        f"Data structure for region {region_key}: {dict(data_struct_all[region_key])}"
    )  # Debugging line to check the structure of the data for each region

    # -- Grab the x, y, z components for each region, base, and variant for debugging purposes --
    for region, bases in data_struct_all.items():
        for base, variants in bases.items():
            for variant, comps in variants.items():
                x = comps.get("x")
                y = comps.get("y")
                z = comps.get("z")  # optional, no computation
                print(region, base, variant, x, y)

    # 1. ~~~~ Save original baseline magnetization angles before loop modified them ~~~~
    baseline_array_mesh = array.print_summary()
    baseline_mag_angles = list(baseline_array_mesh["magnetization_angles"])

    import pandas as pd

    geom_df = pd.DataFrame(
        {
            "device_index": range(len(device_centers)),
            "center_x_nm": [c[0] for c in device_centers],
            "center_y_nm": [c[1] for c in device_centers],
            "geometry_angle_deg": geometry_angles,
            "baseline_mag_angle_deg": baseline_mag_angles,
        }
    )

    geom_df.to_csv(os.path.join(output_dir, "device_geometry.csv"), index=False)
    print(f"[INFO] Saved device_geometry.csv")

    for i, (center, m_angle, g_angle) in enumerate(
        zip(device_centers, baseline_mag_angles, geometry_angles)
    ):
        print(f"Device {i}: center={center}, geom={g_angle:.0f}°, mag={m_angle:.0f}°")

    # ---- HELPER: Find N nearest neighbors by spatial proximity ----
    def get_nearest_neighbors(
        device_centers, source_idx, n_neighbors=8, exclude_indices=None, spacing_nm=140
    ):
        """
        Return the N nearest neighbors by Euclidean distance,
        regardless of sublattice orientation. Only considers devices within sqrt(2) * spacing_nm (diagonal distance).
        """

        max_dist = spacing_nm * 1.05

        print(f"\nSource = {source_idx}")
        print(f"Source center = {device_centers[source_idx]}")

        if exclude_indices is None:
            exclude_indices = set()
        else:
            exclude_indices = set(exclude_indices)

        distances = np.linalg.norm(
            np.asarray(device_centers) - np.asarray(device_centers[source_idx]), axis=1
        )

        distances[source_idx] = np.inf

        for idx in exclude_indices:
            if 0 <= idx < len(distances):
                distances[idx] = np.inf

        order = np.argsort(distances)

        print("Nearest neighbors:")
        for i in order[:n_neighbors]:
            print(
                f"  idx={i:3d}, "
                f"center={device_centers[i]}, "
                f"dist={distances[i]:.1f}"
            )

        return [
            int(i)
            for i in np.argsort(distances)[:n_neighbors]
            if np.isfinite(distances[i]) and distances[i] <= max_dist
        ]

    # ---- HELPER: Masked mean field magnitude in Oe at a set of target device indices ----
    def compute_field_magnitude_oe_masked(
        array,
        data_struct_all,
        candidate_indices,
        device_centers,
        geometry_angles,
        magnetization_angles,
        step_idx,
        npz_dir_processed,
    ):
        print(
            f"[DEBUG] Injection device {center_device_idx} angle in superposition: {magnetization_angles[center_device_idx]}"
        )
        # OE_TO_TESLA = 1e-4
        B_TO_OE = 1e4
        reverse_fields = {}

        for cand_idx in candidate_indices:
            cx, cy = device_centers[cand_idx]
            geom_angle = geometry_angles[cand_idx]
            original_angle = magnetization_angles[cand_idx]

            # ---- Step A: Exclude candidate from superposition ----
            array.set_device_magnetization(index=cand_idx, angle=np.nan)
            current_mesh = array.print_summary()
            magnetization_angles_removed = list(current_mesh["magnetization_angles"])

            canvas_struct = run_superposition_multiprocessing(
                data_struct_all=data_struct_all,
                device_centers=device_centers,
                geometry_angles=geometry_angles,
                magnetization_angles=magnetization_angles_removed,
                cell_size_x=cell_size_x,
                cell_size_y=cell_size_y,
            )

            # ---- Step B: Export canvas to temp dir ----
            candidate_dir = os.path.join(
                npz_dir_processed,
                f"cascade_step{step_idx}",
                f"candidate_{cand_idx}_excluded",
            )
            os.makedirs(candidate_dir, exist_ok=True)
            export_canvas_as_npz_frames(canvas_struct, candidate_dir, frame_index=0)

            # ---- Step C: Restore candidate angle ----
            array.set_device_magnetization(index=cand_idx, angle=original_angle)

            # ---- Step D: Extract masked field via compute_regions ----
            cx_int = np.int64(np.round(cx))
            cy_int = np.int64(np.round(cy))

            input_args = {
                "npz_directory": candidate_dir,
                "cell_size_x": cell_size_x,
                "cell_size_y": cell_size_y,
                "centers": [(cx_int, cy_int)],
                "sizes": [(diameter_x_nm, diameter_y_nm)],
                "angles": [geom_angle],
                "translation": True,
                "prefix": "B_demag",
                "mask_mode": "file",
                "mask_file_path": mask_file_path,
                "mask_prefix": mask_prefix,
            }

            regions = region_processor(
                output_path=os.path.join(candidate_dir, "B_demag_masked.npz"),
                compute_fn=compute_regions(input_args),
                use_cached=False,
                description=f"B_demag masked for candidate {cand_idx}",
            )

            # ---- Step E: Extract masked_x / masked_y and average ----
            frame_data = regions.get("0", next(iter(regions.values())))
            region_key = f"center_{cx_int}_{cy_int}"
            region = frame_data.get(region_key, next(iter(frame_data.values())))

            if "masked_x" in region and "masked_y" in region:
                hx = np.array(region["masked_x"], dtype=float)
                hy = np.array(region["masked_y"], dtype=float)
            elif "x" in region and "y" in region:
                hx = np.array(region["x"], dtype=float)
                hy = np.array(region["y"], dtype=float)
            else:
                print(
                    f"[WARNING] No x/y found for candidate {cand_idx}. Keys: {list(region.keys())}"
                )
                reverse_fields[cand_idx] = {
                    "H_reverse": 0.0,
                    "H_mag": 0.0,
                    "H_angle": 0.0,
                    "H_angle_vs_mag": 0.0,
                    "Hc": 105.0,
                }
                continue

            hx_mean = float(np.nanmean(hx)) * B_TO_OE
            hy_mean = float(np.nanmean(hy)) * B_TO_OE

            # Free disk space - delete this candidate's canvas now that we've extracted what we need
            import shutil

            shutil.rmtree(candidate_dir, ignore_errors=True)

            # current magnetization direction of candidate
            theta = np.deg2rad(original_angle)
            mx = np.cos(theta)
            my = np.sin(theta)

            # reverse driving field
            # magnitude of stray field
            H_mag = np.sqrt(hx_mean**2 + hy_mean**2)
            # positive means demag field points against the magnetization (tries to flip)
            # negative means demag field points along magnetization (stabilizes)
            H_reverse = hx_mean * mx + hy_mean * my
            H_angle = float(np.degrees(np.arctan2(hy_mean, hx_mean))) % 360
            H_angle_vs_mag = (H_angle - original_angle) % 360
            reverse_fields[cand_idx] = {
                "H_reverse": H_reverse,
                "H_mag": H_mag,
                "H_angle": H_angle,
                "H_angle_vs_mag": H_angle_vs_mag,
            }
            # debug
            print(f"[DEBUG] Device {cand_idx}")
            # geom angle mag angle hx hy mx my dot rev
            print(f"")
            print(
                f"[CASCADE] Device {cand_idx} @ ({cx},{cy}) nm: {H_reverse:.2f} Oe (geom={geom_angle:.1f}deg) (mag={original_angle:.1f}deg) (hx_mean={hx_mean}) (hy_mean={hy_mean}) mx,my:({mx},{my}) H_mag:{H_mag}"
            )

        return reverse_fields

    # ===========================================================================
    # ---- CASCADE SIMULATION ----
    # ===========================================================================

    # COERCIVITY PARAMETERS
    HC_ANGLES = np.array([0, 10, 15, 20, 30, 40, 45, 50, 60, 75, 80, 90])
    HC_VALUES = np.array(
        [
            103.86599,
            77.16371847,
            75.97317,
            71.72714359,
            66.17286474,
            65.40931732,
            64.44472881,
            60.5408205,
            46.51648852,
            22.76304784,
            14.96803626,
            0,
        ],
        dtype=float,
    )

    def coercivity_from_field_angle(field_angle_deg, easy_axis_deg):
        """
        Calculate Hc using the acute angle between local field and island easy axis.
        Equivalent to the working propagation script.
        """

        if not np.isfinite(field_angle_deg):
            return 105.0

        theta = abs(((field_angle_deg - easy_axis_deg + 90) % 180) - 90)

        theta = np.clip(theta, 0, 90)

        return float(np.interp(theta, HC_ANGLES, HC_VALUES))
    
    def injection_device(device_idx, baseline_mag_angles):
        device_angle = baseline_mag_angles[device_idx]
        new_device_angle = (device_angle + 180) % 360
        array.set_device_magnetization(index=device_idx, angle=new_device_angle)
        print(
        f"[CASCADE] Flipped device {device_idx}: {device_angle}deg -> {new_device_angle}deg"
        )


    OE_TO_TESLA = 1e-4
    MAX_STEPS = 10
    # COERCIVITY_OE = 20
    STOP_FIELD_OE = 10
    NUM_NEIGHBORS = 8

    # ---- NEW: Flip-selection mode for the cascade ----
    # "max"          -> original behavior: among candidates exceeding coercivity this
    #                   step, flip only the single strongest one (frontier becomes
    #                   that one device).
    # "all_eligible" -> flip every candidate that exceeds coercivity this step
    #                   (frontier becomes all of them at once). Eligibility for every
    #                   candidate is still evaluated against the *same* pre-flip field
    #                   state (i.e. a synchronous update within the step) -- this is
    #                   not a serial re-check after each individual flip.
    FLIP_MODE = (
        "max"  # set to "all_eligible" to flip every device above coercivity each step
    )
    BRANCH_FIRST_STEP = True  # flip all eligible at step 0 regardless of FLIP_MODE

    # STEP 6: Mask files masked region extraction would instead give you the field averaged over all pixels inside the island body

    # ---- Mask file (same as Step 6 original) ----
    mask_file_path = os.path.join(npz_directory, "m_full_npz_cache", "m_full000000.npz")
    mask_prefix = "m_full"

    # ---- Reset array to clean baseline ----
    for idx, orig_angle in enumerate(baseline_mag_angles):
        array.set_device_magnetization(index=idx, angle=orig_angle)

    center_device_idx = int(np.argmin(np.sum(np.asarray(device_centers) ** 2, axis=1)))

    # # ---- Find center device index by spatial proximity to sim center ----
    center_device_idx = int(np.argmin(
        np.sum(np.array(device_centers)**2, axis=1)
    ))
    print(
        f"[CASCADE] Center device index: {center_device_idx} at {device_centers[center_device_idx]} nm"
    )

    # ---- Flip center device  ----
    # inject_device_idx = 14
    # center_angle = baseline_mag_angles[center_device_idx]
    # center_angle = baseline_mag_angles[inject_device_idx]
    # new_center_angle = (center_angle + 180) % 360
    # array.set_device_magnetization(index=center_device_idx, angle=new_center_angle)
    # print(
    #     f"[CASCADE] Flipped center device {center_device_idx}: {center_angle}deg -> {new_center_angle}deg"
    # )


    L_device_idx = 44
    # H: 0, V: 42
    BL_dev_idx_H = 0
    BL_dev_idx_V = 42
    # H: 6, V: 47
    TL_dev_idx_H = 6
    TL_dev_idx_V = 47
    # Top
    T_dev_idx = 20

    # injection_device(BL_dev_idx_H, baseline_mag_angles)
    # injection_device(BL_dev_idx_V, baseline_mag_angles)

    # injection_devices = [BL_dev_idx_H, BL_dev_idx_V]
    injection_devices = [center_device_idx]

    for dev in injection_devices:
        injection_device(dev, baseline_mag_angles)

    # ---- Clean up live CSV from previous run ----
    cascade_csv_live = os.path.join(output_dir, "cascade_results_live.csv")
    if os.path.exists(cascade_csv_live):
        os.remove(cascade_csv_live)

    from collections import deque

    # add flipped center
    # flipped_indices = {center_device_idx}
    # active_queue = deque([center_device_idx])

    # flipped_indices = {BL_dev_idx_H, BL_dev_idx_V}
    # active_queue = deque([BL_dev_idx_H, BL_dev_idx_V])
    # flipped_indices = {BL_dev_idx_V}
    # active_queue = deque([BL_dev_idx_V])
    flipped_indices = set(injection_devices)
    current_level = list(injection_devices)
    cascade_log = []
    step_idx = 0

    # ===========================================================================
    # ---- CASCADE LOOP ----
    # ===========================================================================
    while current_level and step_idx < MAX_STEPS:
        next_level = []
        already_flipped_this_step = set()
        for source_idx in current_level:
            print(f"\n[CASCADE] Step {step_idx}: source = {source_idx}")
            print(
                f"[DEBUG] source device {source_idx} center={device_centers[source_idx]}, geom={geometry_angles[source_idx]:.0f} deg"
            )

            # ---- Refresh current array state ----
            current_mesh = array.print_summary()
            magnetization_angles = list(current_mesh["magnetization_angles"])

            # ---- Get neighbors of this one source device ----
            candidate_indices = get_nearest_neighbors(
                device_centers=device_centers,
                source_idx=source_idx,
                n_neighbors=NUM_NEIGHBORS,
                # exclude_indices=set(),
                exclude_indices={source_idx}, # only exclude the source itself (source can't flip itself)
                spacing_nm=sublattice_spacing_x_nm,
            )
            candidate_indices = list(candidate_indices)

            if not candidate_indices:
                print("[CASCADE] No unflipped neighbors. Continuing queue.")
                continue

            canvas_struct = run_superposition_multiprocessing(
                data_struct_all=data_struct_all,
                device_centers=device_centers,
                geometry_angles=geometry_angles,
                magnetization_angles=magnetization_angles,
                cell_size_x=cell_size_x,
                cell_size_y=cell_size_y,
            )

            # ---- Filter nearest neighbors by canvas extent ----
            if "extent" in canvas_struct:
                xmin, xmax, ymin, ymax = canvas_struct["extent"]
                in_window = []
                outside_window = []
                for idx in candidate_indices:
                    cx, cy = device_centers[idx]
                    if xmin <= cx <= xmax and ymin <= cy <= ymax:
                        in_window.append(idx)
                    else:
                        outside_window.append(idx)
                candidate_indices = in_window

            # --- Extract source device magnetization magnitude from canvas ----
            region_key_canvas = list(canvas_struct.keys())[0]
            print(
                f"[DEBUG] canvas_struct region keys: {list(canvas_struct[region_key_canvas].keys())}"
            )
            for k, v in canvas_struct[region_key_canvas].items():
                if isinstance(v, dict):
                    print(f"[DEBUG]   '{k}' -> dict with keys: {list(v.keys())}")
                elif hasattr(v, "shape"):
                    print(f"[DEBUG]   '{k}' -> array shape: {v.shape}")
                else:
                    print(f"[DEBUG]   '{k}' -> {type(v)}")
            mx_canvas = (
                canvas_struct.get(region_key_canvas, {})
                .get("m_full", {})
                .get("masked", {})
                .get("x", None)
            )
            my_canvas = (
                canvas_struct.get(region_key_canvas, {})
                .get("m_full", {})
                .get("masked", {})
                .get("y", None)
            )

            magnetization_mag_Oe = np.nan
            if mx_canvas is not None and my_canvas is not None:
                cx_src, cy_src = device_centers[source_idx]
                px_src = int(np.round(cx_src / cell_size_x))
                py_src = int(np.round(cy_src / cell_size_y))

                half_x = int(np.round(diameter_x_nm / cell_size_x / 2))
                half_y = int(np.round(diameter_y_nm / cell_size_y / 2))

                mx_region = mx_canvas[
                    py_src - half_y : py_src + half_y, px_src - half_x : px_src + half_x
                ]
                my_region = my_canvas[
                    py_src - half_y : py_src + half_y, px_src - half_x : px_src + half_x
                ]

                mask = (np.abs(mx_region) + np.abs(my_region)) > 0
                if np.any(mask):
                    mx_mean = float(np.nanmean(mx_region[mask]))
                    my_mean = float(np.nanmean(my_region[mask]))
                    magnetization_mag_Oe = float(np.sqrt(mx_mean**2 + my_mean**2))
                else:
                    magnetization_mag_Oe = np.nan

            step_output_dir = os.path.join(npz_dir_processed, f"cascade_step{step_idx}")

            os.makedirs(step_output_dir, exist_ok=True)

            export_canvas_as_npz_frames(canvas_struct, step_output_dir, frame_index=0)

            # ---- DEBUG: Inspect B_demag structure ----
            region_key_canvas = list(canvas_struct.keys())[0]
            b_demag_val = canvas_struct[region_key_canvas].get("B_demag", None)
            print(f"[DEBUG] B_demag type: {type(b_demag_val)}")
            if isinstance(b_demag_val, dict):
                print(f"[DEBUG] B_demag dict keys: {list(b_demag_val.keys())}")
            elif hasattr(b_demag_val, "shape"):
                print(
                    f"[DEBUG] B_demag is array, shape: {b_demag_val.shape}, max: {np.nanmax(np.abs(b_demag_val)):.6f} T = {np.nanmax(np.abs(b_demag_val))/OE_TO_TESLA:.2f} Oe"
                )
            elif b_demag_val is None:
                print(f"[DEBUG] B_demag is None — all keys under region:")
                for k, v in canvas_struct[region_key_canvas].items():
                    if isinstance(v, dict):
                        print(f"[DEBUG]   '{k}' -> dict keys: {list(v.keys())}")
                    elif hasattr(v, "shape"):
                        print(
                            f"[DEBUG]   '{k}' -> array shape: {v.shape}, max: {np.nanmax(np.abs(v)):.6f}"
                        )
                    else:
                        print(f"[DEBUG]   '{k}' -> {type(v)}")

            # ---- DEBUG: Inspect canvas_struct keys ----
            print(f"[DEBUG] canvas_struct top-level keys: {list(canvas_struct.keys())}")
            for top_key, top_val in canvas_struct.items():
                if isinstance(top_val, dict):
                    print(
                        f"[DEBUG]   canvas_struct['{top_key}'] keys: {list(top_val.keys())}"
                    )
                elif hasattr(top_val, "shape"):
                    print(
                        f"[DEBUG]   canvas_struct['{top_key}'] shape: {top_val.shape}, max: {np.nanmax(np.abs(top_val)):.6f}"
                    )

            masked_val = canvas_struct[region_key_canvas]["m_full"]["masked"]
            if isinstance(masked_val, dict):
                print(f"[DEBUG] m_full masked keys: {list(masked_val.keys())}")
            elif hasattr(masked_val, "shape"):
                print(f"[DEBUG] m_full masked is array, shape: {masked_val.shape}")

            # ---- Masked region extraction + reverse field per candidate ----
            reverse_fields = compute_field_magnitude_oe_masked(
                array=array,
                data_struct_all=data_struct_all,
                candidate_indices=candidate_indices,
                device_centers=device_centers,
                geometry_angles=geometry_angles,
                magnetization_angles=magnetization_angles,
                step_idx=step_idx,
                npz_dir_processed=npz_dir_processed,
            )

            # ---- After compute_field_magnitude_oe_masked returns ----
            for idx, v in reverse_fields.items():
                # Hc = coercivity_from_field_angle(
                #     field_angle_deg=v["H_angle"],
                #     easy_axis_deg=geometry_angles[idx]
                # )

                Hc = STOP_FIELD_OE
                reverse_fields[idx]["Hc"] = Hc

            # ---- DEBUG: Inspect raw field values ----
            print(f"\n[DEBUG] Raw field inspection for cascade step {step_idx}")

            # Part 1: Canvas-level sanity check
            cx_center, cy_center = device_centers[center_device_idx]
            px_center = int(np.round(cx_center / cell_size_x))
            py_center = int(np.round(cy_center / cell_size_y))
            region_key_canvas = list(canvas_struct.keys())[0]  # "center_1500_1500"
            bx_canvas = (
                canvas_struct.get(region_key_canvas, {}).get("B_demag", {}).get("x", None)
            )
            by_canvas = (
                canvas_struct.get(region_key_canvas, {}).get("B_demag", {}).get("y", None)
            )
            if bx_canvas is not None:
                print(f"[DEBUG] Canvas B_demag shape: {bx_canvas.shape}")
                print(
                    f"[DEBUG] Canvas B_demag global max: {np.nanmax(np.abs(bx_canvas)):.6f} T"
                )
                print(
                    f"[DEBUG] Canvas B_demag global max in Oe: {np.nanmax(np.abs(bx_canvas)) / OE_TO_TESLA:.2f} Oe"
                )
                print(
                    f"[DEBUG] Canvas B_demag at center pixel ({px_center},{py_center}): Bx={bx_canvas[py_center, px_center]:.6f}, By={by_canvas[py_center, px_center]:.6f}"
                )

            # Part 2: Per-candidate pixel check directly from canvas (no regions_batch needed)
            print(f"[DEBUG] reverse_fields from masked extraction: {reverse_fields}")
            for idx in candidate_indices[:4]:
                cx_c, cy_c = device_centers[idx]
                px_c = int(np.round(cx_c / cell_size_x))
                py_c = int(np.round(cy_c / cell_size_y))
                if bx_canvas is not None:
                    bx_val = bx_canvas[py_c, px_c]
                    by_val = by_canvas[py_c, px_c]
                    mag_T = np.sqrt(bx_val**2 + by_val**2)
                    print(
                        f"[DEBUG] Device {idx} canvas pixel ({px_c},{py_c}): "
                        f"Bx={bx_val:.6f} By={by_val:.6f} "
                        f"|B|={mag_T:.6f} T = {mag_T/OE_TO_TESLA:.2f} Oe"
                    )

            # H_rev as flipping criterion
            # max_field = max(v['H_reverse'] for v in reverse_fields.values())
            # ---- H_mag as flipping criterion
            max_field = max(v["H_reverse"] for v in reverse_fields.values())

            print(f"[CASCADE] Max reverse field: {max_field:.2f} Oe | (angle-dependent Hc)")

            # ---- Select candidates exceeding coercivity ----
            eligible = []

            for idx, v in reverse_fields.items():

                Hc = v["Hc"]  # use stored value

                # ---- Hardcoded Hc for testing ----
                # Hc = 20

                # ---- SWITCHING CRITERION ----
                margin = np.abs(v["H_reverse"]) - Hc
                # margin = v["H_mag"] - Hc

                # print(
                #     f"[CASCADE] Device {idx}: "
                #     f"H_reverse={v['H_reverse']:.2f} Oe "
                #     f"Hc={Hc:.2f} Oe "
                #     f"margin={margin:.2f} Oe"
                # )

                print(
                    f"[CASCADE] Device {idx}: "
                    f"H_reverse={v['H_reverse']:.2f} Oe "
                    f"Hc={Hc:.2f} Oe "
                    f"margin={margin:.2f} Oe"
                )

                # if margin > 0:
                #     eligible.append(
                #         (idx, v["H_reverse"], Hc)
                #     )

                if v["H_reverse"] < 0 and margin > 0:
                    eligible.append((idx, v["H_reverse"], Hc))

            eligible.sort(key=lambda x: abs(x[1]), reverse=True)

            if not eligible:
                print(
                    f"[CASCADE] No candidates exceed coercivity. Max was {max_field:.2f} Oe. Continuing queue."
                )


                cascade_log.append(
                    {
                        "step": step_idx,
                        "source": source_idx,
                        "source_mag_angle": magnetization_angles[source_idx],  
                        "magnetization_mag_Oe": magnetization_mag_Oe,
                        "candidates": candidate_indices,
                        "reverse_fields_oe": reverse_fields,
                        "max_reverse_field_oe": max_field,
                        "flipped_device": None,
                        "flipped_devices": [],
                        "magnetization_angles_snapshot": list(magnetization_angles),
                    }
                )
                continue

            # Branch first step, max next steps

            if eligible:
                if BRANCH_FIRST_STEP and step_idx == 0:
                    to_flip = [idx for idx, _, _ in eligible]
                elif FLIP_MODE == "all_eligible":
                    to_flip = [idx for idx, _, _ in eligible]
                else:
                    to_flip = [eligible[0][0]]
            else:
                to_flip = []

            # Actual flips
            actual_flips = [idx for idx in to_flip
                if idx not in already_flipped_this_step
                and idx not in flipped_indices]
            # ---- Log this step (to_flip now defined) ----
            cascade_log.append(
                {
                    "step": step_idx,
                    "source": source_idx,
                    "source_mag_angle": magnetization_angles[source_idx],  # ← add this
                    "magnetization_mag_Oe": magnetization_mag_Oe,
                    "candidates": candidate_indices,
                    "reverse_fields_oe": reverse_fields,
                    "max_reverse_field_oe": max_field,
                    "flipped_device": actual_flips[0] if actual_flips else None,
                    "flipped_devices": actual_flips,
                    "magnetization_angles_snapshot": list(magnetization_angles),
                }
            )

            # ---- Live CSV ----
            import csv

            cascade_csv_live = os.path.join(output_dir, "cascade_results_live.csv")
            write_header = not os.path.exists(cascade_csv_live)
            with open(cascade_csv_live, "a", newline="", encoding="utf-8") as f:
                fieldnames = [
                    "step",
                    "source_idx",
                    "source_mag_angle_deg",
                    "device_index",
                    "center_x_nm",
                    "center_y_nm",
                    "geometry_angle_deg",
                    "magnetization_angle_deg",
                    "magnetization_mag_Oe",
                    "reverse_field_Oe",
                    "reverse_field_angle_deg",
                    "H_angle_vs_mag_deg",
                    "H_mag_Oe",
                    "Hc_Oe",
                    "flipped_this_step",
                    "max_field_this_step_Oe",
                    "post_flip",
                ]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if write_header:
                    writer.writeheader()
                for idx, field_dict in reverse_fields.items():
                    cx, cy = device_centers[idx]
                    writer.writerow(
                        {
                            "step": step_idx,
                            "source_idx": source_idx,
                            "source_mag_angle_deg": magnetization_angles[source_idx],
                            "device_index": idx,
                            "center_x_nm": np.int64(np.round(cx)),
                            "center_y_nm": np.int64(np.round(cy)),
                            "geometry_angle_deg": geometry_angles[idx],
                            "magnetization_angle_deg": list(
                                array.print_summary()["magnetization_angles"]
                            )[idx],
                            "magnetization_mag_Oe": magnetization_mag_Oe,
                            "reverse_field_Oe": field_dict["H_reverse"],
                            "reverse_field_angle_deg": field_dict["H_angle"],
                            "H_angle_vs_mag_deg": field_dict["H_angle_vs_mag"],
                            "H_mag_Oe": field_dict["H_mag"],
                            "Hc_Oe": field_dict["Hc"],
                            "flipped_this_step": idx in actual_flips,
                            "max_field_this_step_Oe": max_field,
                            "post_flip": False,

                        }
                    )
                f.flush()

            # ---- Apply flips and add to queue ----
            for idx in actual_flips:
                already_flipped_this_step.add(idx)
                old_angle = list(array.print_summary()["magnetization_angles"])[idx]
                new_angle = (old_angle + 180) % 360
                array.set_device_magnetization(index=idx, angle=new_angle)
                print(f"[CASCADE] Flip accepted: device={idx}, H_reverse={reverse_fields[idx]['H_reverse']:.2f} Oe")
                flipped_indices.add(idx)
                next_level.append(idx)

            # ---- Post-flip field evaluation ----
            if actual_flips:
                post_mesh = array.print_summary()
                post_mag_angles = list(post_mesh["magnetization_angles"])
                post_candidates = set()
                for flipped_idx in actual_flips:
                    neighbors = get_nearest_neighbors(
                        device_centers=device_centers,
                        source_idx=flipped_idx,
                        n_neighbors=NUM_NEIGHBORS,
                        exclude_indices={flipped_idx},
                        spacing_nm=sublattice_spacing_x_nm,
                    )
                    post_candidates.update(neighbors)
                post_candidates = list(post_candidates)

                post_reverse_fields = compute_field_magnitude_oe_masked(
                    array=array,
                    data_struct_all=data_struct_all,
                    candidate_indices=post_candidates,
                    device_centers=device_centers,
                    geometry_angles=geometry_angles,
                    magnetization_angles=post_mag_angles,
                    step_idx=step_idx,
                    npz_dir_processed=npz_dir_processed,
                )
                for idx, v in post_reverse_fields.items():
                    post_reverse_fields[idx]["Hc"] = 10

                with open(cascade_csv_live, "a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    for idx, field_dict in post_reverse_fields.items():
                        cx, cy = device_centers[idx]
                        writer.writerow({
                            "step": step_idx,
                            "source_idx": source_idx,
                            "source_mag_angle_deg": post_mag_angles[source_idx],
                            "device_index": idx,
                            "center_x_nm": np.int64(np.round(cx)),
                            "center_y_nm": np.int64(np.round(cy)),
                            "geometry_angle_deg": geometry_angles[idx],
                            "magnetization_angle_deg": post_mag_angles[idx],
                            "magnetization_mag_Oe": np.nan,
                            "reverse_field_Oe": field_dict["H_reverse"],
                            "reverse_field_angle_deg": field_dict["H_angle"],
                            "H_angle_vs_mag_deg": field_dict["H_angle_vs_mag"],
                            "H_mag_Oe": field_dict["H_mag"],
                            "Hc_Oe": field_dict["Hc"],
                            "flipped_this_step": False,
                            "max_field_this_step_Oe": max_field,
                            "post_flip": True,
                        })
                    f.flush() 

        current_level = next_level
        step_idx += 1
        

    # ===========================================================================
    # ---- CASCADE SUMMARY ----
    # ===========================================================================
    print("\n" + "=" * 60)
    print(
        f"[CASCADE COMPLETE] {step_idx} steps | {len(flipped_indices)} devices flipped"
    )
    print(f"Flipped indices: {sorted(flipped_indices)}")

    for entry in cascade_log:
        top = sorted(
            [(i, v["H_reverse"]) for i, v in entry["reverse_fields_oe"].items()],
            key=lambda x: -x[1],
        )
        # top = sorted(
        #     [(i, v['H_mag']) for i, v in entry["reverse_fields_oe"].items()],
        #     key=lambda x: -x[1]
        # )
        top_str = ", ".join(f"dev{i}={f:.1f}Oe" for i, f in top[:4])
        print(
            f"  Step {entry['step']}: source={entry['source']} | max={entry['max_reverse_field_oe']:.1f} Oe | top: {top_str}"
        )
    print("=" * 60)

    # ===========================================================================
    # ---- STEP 7: Save Cascade Results ----
    # ===========================================================================

    import pandas as pd

    cascade_rows = []

    for entry in cascade_log:
        step = entry["step"]

        for idx, field_dict in entry["reverse_fields_oe"].items():
            reverse_field = field_dict["H_reverse"]
            H_mag = field_dict["H_mag"]
            H_angle = field_dict["H_angle"]

            cx, cy = device_centers[idx]
            cx = np.int64(np.round(cx))
            cy = np.int64(np.round(cy))

            cascade_rows.append(
                {
                    "step": step,
                    "source_idx": entry["source"],
                    "source_mag_angle_deg": entry.get("source_mag_angle", np.nan),
                    "device_index": idx,
                    "center_x_nm": cx,
                    "center_y_nm": cy,
                    "geometry_angle_deg": geometry_angles[idx],
                    "magnetization_angle_deg": entry["magnetization_angles_snapshot"][idx],
                    "magnetization_mag_Oe": entry.get("magnetization_mag_Oe", np.nan),
                    "reverse_field_Oe": reverse_field,
                    "reverse_field_angle_deg": H_angle,
                    "H_angle_vs_mag_deg": field_dict["H_angle_vs_mag"],
                    "H_mag_Oe": H_mag,
                    "Hc_Oe": field_dict["Hc"],
                    "flipped_this_step": idx in (entry.get("flipped_devices") or []),
                    "max_field_this_step_Oe": entry["max_reverse_field_oe"],
                }
            )

    cascade_df = pd.DataFrame(cascade_rows)

    cascade_csv = os.path.join(output_dir, "cascade_results.csv")
    cascade_npz = os.path.join(output_dir, "cascade_results.npz")

    cascade_df.to_csv(cascade_csv, index=False)

    np.savez(
        cascade_npz,
        step=cascade_df["step"].to_numpy(),
        source_idx=cascade_df["source_idx"].to_numpy(),
        source_mag_angle_deg=cascade_df["source_mag_angle_deg"].to_numpy(),
        device_index=cascade_df["device_index"].to_numpy(),
        center_x_nm=cascade_df["center_x_nm"].to_numpy(),
        center_y_nm=cascade_df["center_y_nm"].to_numpy(),
        geometry_angle_deg=cascade_df["geometry_angle_deg"].to_numpy(),
        magnetization_angle_deg=cascade_df["magnetization_angle_deg"].to_numpy(),
        magnetization_mag_Oe=cascade_df["magnetization_mag_Oe"].to_numpy(),
        reverse_field_Oe=cascade_df["reverse_field_Oe"].to_numpy(),
        reverse_field_angle_deg=cascade_df["reverse_field_angle_deg"].to_numpy(),
        H_angle_vs_mag=cascade_df["H_angle_vs_mag_deg"].to_numpy(),
        H_mag_Oe=cascade_df["H_mag_Oe"].to_numpy(),
        Hc_Oe=cascade_df["Hc_Oe"].to_numpy(),
        flipped_this_step=cascade_df["flipped_this_step"].to_numpy(dtype=bool),
        max_field_this_step_Oe=cascade_df["max_field_this_step_Oe"].to_numpy(),
    )

    print(f"[STEP 7] Saved cascade CSV : {cascade_csv}")
    print(f"[STEP 7] Saved cascade NPZ : {cascade_npz}")

    print("\nFirst few cascade entries:")
    print(cascade_df.head())
