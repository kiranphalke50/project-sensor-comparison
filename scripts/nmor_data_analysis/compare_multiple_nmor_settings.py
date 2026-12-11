# script to compare multiple nmor/zurichbox settings for the same dipole frequency
# manually load the list of epochs to be read
# so far the script is written to compare the LPF order, bandwidth and PID Kp
# plot the average evoked response for each setting and compare them,
# along with the original dipole signal (same for all cases), and the TMS trigger channel (same for all cases)
# NOTE : for data with different Kp, we may have to adjust the scaling factor (but thats for later)
# here target is to see if any of these settings give faster recovery from the TMS pulse
# and also to see if the dipole amplitude is affected by the LPF settings

import os
from pathlib import Path

import matplotlib.pyplot as plt
import mne


epoch_list_to_compare = [
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o3bw50p50m_run-01_000_raw_orig-epo.fif",
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o3bw50p100m_run-01_000_raw_orig-epo.fif",
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o3bw50p200m_run-01_000_raw_orig-epo.fif",
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o3bw100p50m_run-01_000_raw_orig-epo.fif",
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o3bw100p100m_run-01_000_raw_orig-epo.fif",
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o3bw100p200m_run-01_000_raw_orig-epo.fif",
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o4bw50p50m_run-01_000_raw_orig-epo.fif",
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o4bw50p100m_run-01_000_raw_orig-epo.fif",
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o4bw50p200m_run-01_000_raw_orig-epo.fif",
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o4bw100p50m_run-01_000_raw_orig-epo.fif",
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o4bw100p100m_run-01_000_raw_orig-epo.fif",
    "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-nmor3o4bw100p200m_run-01_000_raw_orig-epo.fif",
]

# project folder (check if the BLUEBEAR environment variable is set to 1, only set when calling the script from .sh script on BlueBEAR)
bluebear = os.environ.get("BLUEBEAR", "0") == "1"
base_folder = (
    Path(r"/rds/projects/k/kowalcau-tms-opm-meg/project-sensor_comparison")
    if bluebear
    else Path(r"T:\project-sensor_comparison")
)
epoch_folder = base_folder / "derivatives" / "sub-dipole67Hz" / "evoked_response"
plot_folder = (
    base_folder / "derivatives" / "sub-dipole67Hz" / "nmor_settings_comparison_plots"
)
plot_folder.mkdir(parents=True, exist_ok=True)

# channel numbers in the data
mag_data_channel = 0
stim_channel = 1
raw_dipole_channel = 2
puc_data_channel = 3

# crop settings for zoomed in plots
CROP_TIME_START = -0.05
CROP_TIME_END = 0.1

# load all the epochs in the list and store them in a dictionary
epochs_dict = {}
label_dict = {}  # dictionary containing xx from acq-xx int he epoch file name, to be used for plotting
evoked_dict = {}
cropped_epochs_dict = {}
cropped_evoked_dict = {}

for epoch_file in epoch_list_to_compare:
    epoch_path = epoch_folder / epoch_file
    if epoch_path.exists():
        epochs_dict[epoch_file] = mne.read_epochs(epoch_path)
        evoked_dict[epoch_file] = epochs_dict[epoch_file].average()

        cropped_epochs_dict[epoch_file] = (
            epochs_dict[epoch_file]
            .copy()
            .crop(tmin=CROP_TIME_START, tmax=CROP_TIME_END, include_tmax=True)
        )
        cropped_evoked_dict[epoch_file] = cropped_epochs_dict[epoch_file].average()

        # Extract the label from the epoch file name
        label = epoch_file.split(
            "_"
        )[
            2
        ].split(
            "-"
        )[
            1
        ]  # sub-, task-, acq- are the first three parts of the filename, we want the acq- part
        label_dict[epoch_file] = label
    else:
        print(f"Epoch file {epoch_file} not found in {epoch_folder}. Skipping.")

# get the raw dipole data (does not need a dict since same for all epochs)
raw_dipole_data = epochs_dict[list(epochs_dict.keys())[0]].get_data()[
    :, raw_dipole_channel, :
]
raw_dipole_average = raw_dipole_data.mean(axis=0)  # used for plotting

cropped_raw_dipole_data = cropped_epochs_dict[
    list(cropped_epochs_dict.keys())[0]
].get_data()[:, raw_dipole_channel, :]
cropped_raw_dipole_average = cropped_raw_dipole_data.mean(axis=0)

# get the TMS trigger channel data (does not need a dict since same for all epochs)
tms_trigger_data = epochs_dict[list(epochs_dict.keys())[0]].get_data()[
    :, stim_channel, :
]
tms_trigger_average = tms_trigger_data.mean(axis=0)  # used for plotting

cropped_tms_trigger_data = cropped_epochs_dict[
    list(cropped_epochs_dict.keys())[0]
].get_data()[:, stim_channel, :]
cropped_tms_trigger_average = cropped_tms_trigger_data.mean(axis=0)

# prepare the fieldline data for the same case to compare with each of the nmor settings, for the same dipole frequency
fieldline_evoked_filename = "sub-dipole67Hz_task-dipoleTMSwithPUC_acq-fieldline3_run-01_raw_orig-epo.fif"
fieldline_evoked_data = mne.read_epochs(epoch_folder / fieldline_evoked_filename).average()
cropped_fieldline_evoked_data = fieldline_evoked_data.copy().crop(
    tmin=CROP_TIME_START, tmax=CROP_TIME_END, include_tmax=True
)


# Simultaneous plots 1 : plot trigger from nmor (y1 axis), raw dipole (y1 axis), on y2 axis one nmor setting plot with fieldline ground truth evoked (create a new plot for each nmor settings)
# no y axis limit for the y1 axis, but limit y2 axis to -25000 to 25000 fT for better comparison
# x axis limit, first, plot for the entire epoch

for epoch_file, evoked in evoked_dict.items():
    label = label_dict[epoch_file]
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Left y-axis
    time_axis = epochs_dict[list(epochs_dict.keys())[0]].times
    ax1.plot(time_axis, tms_trigger_average, color="blue", label="Trigger")
    ax1.plot(time_axis, raw_dipole_average, color="orange", label="Raw Dipole")

    ax1.set_ylabel("Triggers (V)")
    ax1.set_ylim(-0.2, 1.2)

    # Right y-axis
    ax2 = ax1.twinx()
    ax2.plot(time_axis, evoked.data[0] * 1e15, label=f"Evoked ({label})")
    ax2.plot(
        fieldline_evoked_data.times,
        fieldline_evoked_data.data[0] * 1e15,
        color="green",
        label="Fieldline Evoked",
    )

    ax2.set_ylabel("Evoked Response (fT)")
    ax2.set_ylim(-30000, 20000)

    # Put legends in different corners
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(lines1 + lines2, labels1 + labels2)

    ax1.set_xlabel("Time (s)")
    ax1.set_title(f"Trigger and Evoked Responses - {label}")
    ax1.set_xlim(time_axis[0], time_axis[-1])

    plt.tight_layout()
    plt.savefig(plot_folder / f"nmor_settings_comparison_{label}.png")
    plt.close()


# SImultaneous plots 2 : same as simultaneous plot 1, but zoomed in to the TMS pulse region, from -0.01 to 0.05 seconds
# plot the triggers on y1 axis, and evoked responses on y2 axes with different ranges, but same x axis
for epoch_file, cropped_evoked in cropped_evoked_dict.items():
    label = label_dict[epoch_file]
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Left y-axis
    cropped_time_axis = cropped_epochs_dict[list(cropped_epochs_dict.keys())[0]].times
    ax1.plot(cropped_time_axis, cropped_tms_trigger_average, color="blue", label="Trigger")
    ax1.plot(
        cropped_time_axis, cropped_raw_dipole_average, color="orange", label="Raw Dipole"
    )

    ax1.set_ylabel("Triggers (V)")
    ax1.set_ylim(-0.2, 1.2)

    # Right y-axis
    ax2 = ax1.twinx()
    ax2.plot(cropped_time_axis, cropped_evoked.data[0] * 1e15, label=f"Evoked ({label})")
    ax2.plot(
        cropped_fieldline_evoked_data.times,
        cropped_fieldline_evoked_data.data[0] * 1e15,
        color="green",
        label="Fieldline Evoked",
    )

    ax2.set_ylabel("Evoked Response (fT)")
    ax2.set_ylim(-30000, 20000)

    # Put legends in different corners
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(lines1 + lines2, labels1 + labels2)

    ax1.set_xlabel("Time (s)")
    ax1.set_title(f"Trigger and Evoked Responses - {label} (Zoomed in)")
    ax1.set_xlim(cropped_time_axis[0], cropped_time_axis[-1])

    plt.tight_layout()
    plt.savefig(plot_folder / f"nmor_settings_comparison_{label}_zoomed.png")
    plt.close()
