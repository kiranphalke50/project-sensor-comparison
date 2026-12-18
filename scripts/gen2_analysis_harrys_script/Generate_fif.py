import os
from pathlib import Path

import mne
import numpy as np
import pandas as pd

# %% paths and constants

# project folder (check if the BLUEBEAR environment variable is set to 1, only set when calling the script from .sh script on BlueBEAR)
bluebear = os.environ.get("BLUEBEAR", "0") == "1"
base_folder = Path(r"/rds/projects/k/kowalcau-tms-opm-meg/project-sensor_comparison/data") if bluebear else Path(r"T:\project-sensor_comparison\data")

# subject list
subject_list = [
    "sub-all",
    "sub-dipole9Hz",
    "sub-dipole17Hz",
    "sub-dipole32Hz",
    "sub-dipole67Hz",
    "sub-dipole107Hz",
    "sub-dipole209Hz",
    "sub-dipole411Hz"
]
# Scaling factor input, P value of PID on PLL
P1 = 200

# special keyword to find in the filename
condition_keyword = "nmor4"

# Compute the scaling factor
scal_fac = round(-299 * P1 ** (-0.779), 2)

# Define the list of target strings used to import the corresponding csv file
target_strings = ["stream_shift_avg", "trigin1_avg", "auxin0_avg", "auxin1_avg"]

# %% helper functions

# --- File Loading functions ---
# Function to load data from CSV files in the specified directory
def load_data(base_dir, target_strings):
    # Initialize a dictionary to store 'data' and 'header' for each target file
    extracted_files = {key: {"data": None, "header": None} for key in target_strings}

    # Loop through all files in the base directory
    for f in os.listdir(base_dir):
        # Only process CSV files
        if not f.endswith(".csv"):
            continue

        # Generate the full file path for the current file
        file_path = os.path.join(base_dir, f)

        # Check if the file matches any of the target strings
        for key in target_strings:
            if key in f:
                # print the name of the file being processed
                print(f"Processing file: {f}")

                # Read the CSV file content using pandas with a semicolon delimiter
                content = pd.read_csv(file_path, sep=";")

                # Check if the file is a header or data file and assign accordingly
                if "header" in f:
                    extracted_files[key]["header"] = content  # Store header info
                else:
                    extracted_files[key]["data"] = content  # Store data info

    # Return the dictionary containing the extracted data and header information
    return extracted_files


# --- Scaling and Conversion ---
# Function to scale and convert data from a pandas DataFrame to a numpy array
# Only scale data if a scale factor is provided (to convert shift data to field data)
def scale_and_convert(entry, scale_factor=None):
    # if the entry is None, return None to avoid processing
    if entry["data"] is None:
        return {"data": None, "header": None}

    data_np = entry["data"].to_numpy(dtype="float64")  # Convert data to NumPy array
    if scale_factor is not None:  # Only scale if a scale factor is provided
        data_np[:, 2] *= (
            scale_factor  # Apply the scale factor to the data in the third column (value data)
        )
    return {"data": data_np, "header": entry["header"]}


# --- Clean Duplicate Timestamps ---
# Function to remove duplicate timestamps from the data array.
# It cleans the timestamp column and adjusts the timestamps by dividing by a divisor and normalises them.
def remove_repd_timestamps(
    data_array, column_index=1, keep="last", timestamp_divisor=60000000
):
    # If the input data is a pandas DataFrame, convert it to a numpy array
    if isinstance(data_array, pd.DataFrame):
        data_array = data_array.to_numpy()

    # Extract the column that contains the timestamps (given by 'column_index'), it should be column 1
    col_values = data_array[:, column_index]

    # Identify duplicates based on 'last' method
    if keep == "last":
        # Reverse the column, find unique values and get their indices
        _, idx = np.unique(col_values[::-1], return_index=True)
        # Adjust indices back to original order after reversing
        idx = len(col_values) - 1 - idx
    else:
        # If 'keep' is not 'last', retain the first occurrence of each unique timestamp
        _, idx = np.unique(col_values, return_index=True)

    # Sort the indices to restore the data order after removing duplicates
    cleaned = data_array[np.sort(idx)]

    # Normalize the timestamps by dividing by the timestamp_divisor
    # This converts the timestamp into seconds, based on the clockrate of the Zbox
    cleaned[:, column_index] /= timestamp_divisor

    # Normalize the timestamp to start from 0 by subtracting the first timestamp
    cleaned[:, column_index] -= cleaned[0, column_index]

    # Return the cleaned data with unique timestamps
    return cleaned

# --- Build Raw object ---
def build_raw(data_dict, ch_names, ch_types, sfreq):
    # First, remove the entries from ch_names and ch_types whose corresponding data is None in data_dict
    valid_ch_names = []
    valid_ch_types = []
    for ch, ch_type in zip(ch_names, ch_types):
        if data_dict[ch]["data"] is not None:
            valid_ch_names.append(ch)
            valid_ch_types.append(ch_type)

    # Extract the signal (3rd column) for each channel
    channel_signals = [data_dict[ch]["data"][:, 2] for ch in valid_ch_names]

    # Get original lengths for reporting
    original_lengths = {ch: data_dict[ch]["data"].shape[0] for ch in valid_ch_names}

    # Find the minimum length across all channels
    min_len = min(original_lengths.values())

    # Truncate all signals to the minimum length, printing how many values are truncated
    truncated_signals = []
    for ch, sig in zip(valid_ch_names, channel_signals):
        n_truncated = len(sig) - min_len
        if n_truncated > 0:
            print(
                f"Channel '{ch}' truncated by {n_truncated} samples (from {len(sig)} to {min_len})"
            )
        truncated_signals.append(sig[:min_len])

    # Stack into (n_channels x n_times)
    data = np.vstack(truncated_signals)

    # Create MNE info structure
    info = mne.create_info(ch_names=valid_ch_names, sfreq=sfreq, ch_types=valid_ch_types)

    # Return the Raw object
    return mne.io.RawArray(data, info)

# %% main code to generate fif file recursively for all subjects and runs through concatenated CSVs

# input/output paths (input : base/data/subject/daq/runs/concat, output : base/data/subject/meg/)
for subject in subject_list:
    subject_folder = base_folder / subject

    for run_input_folder in Path(subject_folder / "daq").iterdir():
        if not run_input_folder.is_dir():
            continue

        # check if the folder name (daq files from zurich box) contains the special keyword
        if condition_keyword not in run_input_folder.name:
            print(f"Skipping run folder (does not contain '{condition_keyword}'): {run_input_folder}")
            continue

        print(f"Processing run folder: {run_input_folder}")

        run_folder_name = os.path.basename(run_input_folder)
        
        fif_output_folder = subject_folder / "meg"
        os.makedirs(fif_output_folder, exist_ok=True)

        fif_output_filepath = fif_output_folder / f"{run_folder_name}_raw.fif"

        # --- Data Preparation ---

        # data is kept in the concat directory under each run folder
        run_concat_folder = run_input_folder / "concat"

        # skip if the concat folder does not exist or is empty
        if not run_concat_folder.exists() or not any(run_concat_folder.iterdir()):
            print(f"Concat folder does not exist or is empty: {run_concat_folder}")
            continue

        # Load the data from the concat directory, extracting relevant files based on the target strings.
        # This will return a dictionary with the 'data' and 'header' for each target string.
        extracted_files = load_data(run_concat_folder, target_strings)

        # Print the names of the extracted files for verification
        for key, value in extracted_files.items():
            print(f"Extracted '{key}':")
            print(f"  Header:\n{value['header']}")
            print(f"  Data:\n{value['data']}")

        # Structure the data into a dictionary by folder name, containing 'shift_raw', 'B_field', and 'trigin1', and other targeted files.
        # The 'shift_raw' data is extracted as is, and the 'B_field' data is scaled using the scaling factor.
        folder_data = {
            run_folder_name: {
                # The raw shift data from 'stream_shift_avg' is stored here
                "shift_raw": extracted_files["stream_shift_avg"],
                # The 'B_field' data is scaled using a specific factor, converting the raw signal to the correct units (e.g., nanoTesla)
                "B_field": scale_and_convert(
                    extracted_files["stream_shift_avg"], scal_fac * 0.071e-9
                ),
                # The 'trigin1' data is processed without scaling in this case
                "trigin1": scale_and_convert(extracted_files["trigin1_avg"]),
                "auxin0": scale_and_convert(extracted_files["auxin0_avg"]),
                "auxin1": scale_and_convert(extracted_files["auxin1_avg"])
            }
        }

        # Iterate through the data entries for this folder (shift_raw, B_field, trigin1)
        for entry in folder_data[run_folder_name].values():
            if entry["data"] is None:
                continue
            if "data" in entry:
                # Clean duplicate timestamps in each data entry by calling the 'remove_repd_timestamps' function
                # This ensures that we have unique and normalized timestamps for each data channel
                entry["data"] = remove_repd_timestamps(entry["data"], column_index=1)

        # Compute the sampling frequency from the cleaned timestamps
        timestamps = folder_data[run_folder_name]["B_field"]["data"][:, 1]

        # Calculate time difference between first two unique timestamps
        dt = np.diff(timestamps)
        dt = dt[~np.isnan(dt)]  # Remove NaNs
        dt = dt[dt > 0]  # Only keep positive intervals

        if len(dt) == 0:
            raise ValueError(
                "Could not compute sample interval: no valid time differences found."
            )

        # Compute sfreq as the inverse of the first positive time difference
        sfreq = 1.0 / dt[0]
        print(f"Computed sampling frequency from timestamps: {sfreq:.3f} Hz")
        # We have now created a data structure, which can be used as is, or we can convert it to the fif format.

        # Channel names and types for MNE Raw object creation, we cast our gradiometer to the 'mag' channel for 'b' units
        ch_names = ["B_field", "trigin1", "auxin0", "auxin1"]
        ch_types = ["mag", "stim", "stim", "stim"]  # 'mag' for B_field, 'stim' for triggers and auxiliary channels

        # Create the directory if it doesn't exist
        os.makedirs(fif_output_folder, exist_ok=True)

        # Build the Raw object using the structured data (folder_data[folder_name])
        raw = build_raw(folder_data[run_folder_name], ch_names, ch_types, sfreq)

        # Cast the raw object to disk as a .fif file
        raw.save(fif_output_filepath, overwrite=True)
        print(f"Saved: {fif_output_filepath}")
