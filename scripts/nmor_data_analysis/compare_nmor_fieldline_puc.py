# Todo:
# 1. DONE : make sure to use the same (analog?) trigger input from vpixx for both nmor and fieldline systems, so that the epochs are aligned
# 2. plot all results for 9Hz, 17Hz, 32Hz with fixed scale to see the exponential decaying along with the trigger input, PUC from zurich box since its at higher sampling rate,
# 3. plot - pure TMS pulse fieldline and nmor response comparison
# 4. for all results above, make sure to plot a final figure with 2x1 layout, first subplot - averaged trigger input, averaged PUC pulse shape, second subplot, time adjusted, fieldline and nmor sensor's evoked response
# 5. use the dipole recoverability script to quantify at what time each type of sensor can recover the dipoel after TMS pulse (without any filtering or exp correction)
# 6. next data collection - repeat all with smaller dipole 50mV, split function generator signal, to feed to aux input 1 for zurich box, and change stim pc script to stimulate dipole before the TMS trigger
# 7. next data collection : since 400kHz was an overkill, use 60kHz samplign to measure PUC signal using zurich box, just to know if all TMS pulses are aligned or not (they should be!)

import os
from pathlib import Path

import matplotlib.pyplot as plt
import mne


def plot_raw_epochs_10x10(
    epochs,
    c_id=0,
    tmin=0,
    tmax=0,
    conv_factor=1e15,
    title="Raw Epochs",
    plot_folder=None,
    filename="raw_epochs",
    bluebear=False,
):
    """Plot 10x10 grid of epochs."""
    cropped_epochs = epochs.copy().crop(tmin=tmin, tmax=tmax, include_tmax=True)
    n_epochs = cropped_epochs.get_data().shape[0]
    n_rows = 10
    n_cols = 10
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 15))
    for i in range(n_rows):
        for j in range(n_cols):
            idx = i * n_cols + j
            if idx < n_epochs:
                axes[i, j].plot(
                    cropped_epochs.times,
                    cropped_epochs.get_data()[idx, c_id, :] * conv_factor,
                )
                # axes[i, j].set_ylim(-2000, 2000)
                # suppress labels and ticks for bigger plots
                axes[i, j].set_xticks([])
                axes[i, j].set_xlabel("")
                axes[i, j].set_ylabel("")
            else:
                axes[i, j].axis("off")
    plt.tight_layout()
    plt.suptitle(title)

    # save the plot in the subject output folder
    plt.savefig(
        f"{plot_folder}/{filename}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_single_epoch_with_average(
    epochs,
    c_id=0,
    tmin=0,
    tmax=0,
    conv_factor=1e15,
    ylim=(),
    title="Single Epochs with Average",
    plot_folder=None,
    filename="single_epochs_with_average",
    bluebear=False,
):
    # Plot all single epochs with the averaged epoch overlaid in bold
    cropped_epochs = epochs.copy().crop(tmin=tmin, tmax=tmax, include_tmax=True)
    single_epoch_data = cropped_epochs.get_data()[
        :, c_id, :
    ]  # number of epochs x number of time points
    averaged_epoch_data = single_epoch_data.mean(
        axis=0, keepdims=True
    )  # average across epochs
    fig, ax = plt.subplots(figsize=(10, 6))
    for epoch in single_epoch_data:
        ax.plot(cropped_epochs.times, epoch * conv_factor, color="lightgray", alpha=0.5)
    ax.plot(
        cropped_epochs.times,
        averaged_epoch_data[0] * conv_factor,
        color="red",
        linewidth=2,
        label="Average",
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (fT)")
    ax.set_ylim(ylim)
    # plt.axis("tight")
    plt.legend()

    # save the plot in the subject output folder
    plt.savefig(plot_folder / f"{filename}.png")
    plt.close()


# project folder (check if the BLUEBEAR environment variable is set to 1, only set when calling the script from .sh script on BlueBEAR)
bluebear = os.environ.get("BLUEBEAR", "0") == "1"
base_folder = (
    Path(r"/rds/projects/k/kowalcau-tms-opm-meg/project-sensor_comparison")
    if bluebear
    else Path(r"T:\project-sensor_comparison")
)

# subject list - activate all dipoles after debugging
subject_list = [
    "sub-dipole9Hz",
    "sub-dipole17Hz",
    "sub-dipole32Hz",
    "sub-dipole67Hz",
    "sub-dipole107Hz",
    "sub-dipole209Hz",
    "sub-dipole411Hz"
]
for subject_id in subject_list:
    print(f"Processing subject: {subject_id}")
    epoch_folder = base_folder / "derivatives" / subject_id / "evoked_response"
    plot_folder = base_folder / "derivatives" / subject_id / "comparison_plots"
    plot_folder.mkdir(parents=True, exist_ok=True)

    # load epoch files for both nmor and fieldline systems
    search_str_nmor = "*dipoleTMSwithPUC*nmor4*epo.fif"
    file_nmor = list(epoch_folder.glob(search_str_nmor))[
        0
    ]  # assuming only one file matches the search string
    search_str_fieldline = "*dipoleTMSwithPUC*fieldline*epo.fif"
    file_fieldline = list(epoch_folder.glob(search_str_fieldline))[
        0
    ]  # assuming only one file matches the search string

    print(f"Loading nmor epoch file: {file_nmor}")
    print(f"Loading fieldline epoch file: {file_fieldline}")
    
    # load epoched data for both nmor and fieldline systems
    epoch_nmor = mne.read_epochs(file_nmor)
    epoch_fieldline = mne.read_epochs(file_fieldline)

    # load magnetometer channel data for both systems
    mag_channel_nmor = 0
    mag_channel_fieldline = 3
    mag_data_nmor = epoch_nmor.get_data()[:, mag_channel_nmor, :]
    mag_data_fieldline = epoch_fieldline.get_data()[
        :, mag_channel_fieldline, :
    ]

    # load PUC data recorded on both the systems
    puc_channel_nmor = 3  # confirmed
    puc_channel_fieldline = 1  # confirmed
    puc_data_nmor = epoch_nmor.get_data()[:, puc_channel_nmor, :]
    puc_data_fieldline = epoch_fieldline.get_data()[
        :, puc_channel_fieldline, :
    ]

    # load raw dipole data recorded on the nmor system
    raw_dipole_channel_nmor = 2  # confirmed
    raw_dipole_data_nmor = epoch_nmor.get_data()[:, raw_dipole_channel_nmor, :]

    # get evoked response for both fieldline and nmor mag data
    evoked_fieldline = epoch_fieldline.average()
    evoked_nmor = epoch_nmor.average()

    # plot various quantities for comparison between the two systems
    PLOT_START = -0.01  # seconds
    PLOT_END = 0.05  # seconds

    # plot all epochs in 10x10 grid to see the TMS pulse clearly (nmor sensor, fieldline sensor) later add for PUC comparison as well
    plot_raw_epochs_10x10(
        epoch_nmor,
        c_id=mag_channel_nmor,
        tmin=PLOT_START,
        tmax=PLOT_END,
        conv_factor=1e15,
        title="TMS Pulse",
        plot_folder=plot_folder,
        filename=f"raw_TMS_pulse_per_epoch_nmor_sensor_{subject_id}",
        bluebear=bluebear,
    )

    plot_raw_epochs_10x10(
        epoch_fieldline,
        c_id=mag_channel_fieldline,
        tmin=PLOT_START,
        tmax=PLOT_END,
        conv_factor=1e15,
        title="TMS Pulse",
        plot_folder=plot_folder,
        filename=f"raw_TMS_pulse_per_epoch_fieldline_sensor_{subject_id}",
        bluebear=bluebear,
    )

    # Plot all single epochs with the averaged epoch overlaid in bold
    AVG_START = 0.01  # seconds
    AVG_END = 1.5  # seconds
    plot_single_epoch_with_average(
        epoch_nmor,
        c_id=mag_channel_nmor,
        tmin=AVG_START,
        tmax=AVG_END,
        conv_factor=1e15,
        ylim=(-25000, 25000),
        title=f"Single Epochs with Average - {subject_id} - nmor sensor - {AVG_START}-{AVG_END}sec",
        plot_folder=plot_folder,
        filename=f"single_epochs_with_evoked_nmor_sensor_{subject_id}",
        bluebear=bluebear,
    )

    plot_single_epoch_with_average(
        epoch_fieldline,
        c_id=mag_channel_fieldline,
        tmin=AVG_START,
        tmax=AVG_END,
        conv_factor=1e15,
        ylim=(-25000, 25000),
        title=f"Single Epochs with Average - {subject_id} - fieldline sensor - {AVG_START}-{AVG_END}sec",
        plot_folder=plot_folder,
        filename=f"single_epochs_with_evoked_fieldline_sensor_{subject_id}",
        bluebear=bluebear,
    )

    # plot the pick up coil
    PUC_PLOT_START = -0.002  # seconds
    PUC_PLOT_END = 0.002  # seconds

    plot_raw_epochs_10x10(
        epoch_nmor,
        c_id=puc_channel_nmor,
        tmin=PUC_PLOT_START,
        tmax=PUC_PLOT_END,
        conv_factor=1,  # not sure what conversion factor to use for PUC, so using 1 for now
        title="TMS Pulse - PUC",
        plot_folder=plot_folder,
        filename=f"raw_TMS_pulse_per_epoch_nmor_sensor_PUC_{subject_id}",
        bluebear=bluebear,
    )

    plot_raw_epochs_10x10(
        epoch_fieldline,
        c_id=puc_channel_fieldline,
        tmin=PUC_PLOT_START,
        tmax=PUC_PLOT_END,
        conv_factor=1,  # not sure what conversion factor to use for PUC, so using 1 for now
        title="TMS Pulse - PUC",
        plot_folder=plot_folder,
        filename=f"raw_TMS_pulse_per_epoch_fieldline_sensor_PUC_{subject_id}",
        bluebear=bluebear,
    )

    # plot all epochs with averaged epoch overlaid in bold for PUC
    plot_single_epoch_with_average(
        epoch_nmor,
        c_id=puc_channel_nmor,
        tmin=PUC_PLOT_START,
        tmax=PUC_PLOT_END,
        ylim=(-1, 1),
        conv_factor=1,  # not sure what conversion factor to use for PUC, so using 1 for now
        title=f"Single Epochs with Average - {subject_id} - nmor sensor - PUC - {PUC_PLOT_START}-{PUC_PLOT_END}sec",
        plot_folder=plot_folder,
        filename=f"single_epochs_with_evoked_nmor_sensor_PUC_{subject_id}",
        bluebear=bluebear,
    )

    plot_single_epoch_with_average(
        epoch_fieldline,
        c_id=puc_channel_fieldline,
        tmin=PUC_PLOT_START,
        tmax=PUC_PLOT_END,
        ylim=(-1, 1),
        conv_factor=1,  # not sure what conversion factor to use for PUC, so using 1 for now
        title=f"Single Epochs with Average - {subject_id} - fieldline sensor - PUC - {PUC_PLOT_START}-{PUC_PLOT_END}sec",
        plot_folder=plot_folder,
        filename=f"single_epochs_with_evoked_fieldline_sensor_PUC_{subject_id}",
        bluebear=bluebear,
    )

    # plot the raw dipole signal recorded on the nmor system
    plot_single_epoch_with_average(
        epoch_nmor,
        c_id=raw_dipole_channel_nmor,
        tmin=epoch_nmor.times[0],
        tmax=epoch_nmor.times[-1],
        ylim=(-1, 1),
        conv_factor=1,  # not sure what conversion factor to use for raw dipole, so using 1 for now
        title=f"Single Epochs with Average - {subject_id} - nmor sensor - Raw Dipole - {epoch_nmor.times[0]:.2f}-{epoch_nmor.times[-1]:.2f}sec",
        plot_folder=plot_folder,
        filename=f"single_epochs_with_average_raw_dipole_{subject_id}",
        bluebear=bluebear,
    )

    # Simultaneous plots 1 : plot trigger from nmor (y1 axis), raw dipole (y1 axis), evoked from nmor (y2 axis), evoked from fieldline (y2 axis) for comparison
    # no y axis limit for the y1 axis, but limit y2 axis to -25000 to 25000 fT for better comparison
    # x axis limit, first, plot for the entire epoch
    trigger_data = epoch_nmor.get_data()[:, 1, :]  # trigger channel is channel 1 for nmor
    trigger_average = trigger_data.mean(axis=0)
    evoked_nmor = epoch_nmor.average()
    evoked_fieldline = epoch_fieldline.average()
    raw_dipole_nmor = epoch_nmor.get_data()[:, raw_dipole_channel_nmor, :].mean(axis=0)

    # plot the triggers on y1 axis, and evoked responses on y2 axes with different ranges, but same x axis
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Left y-axis
    ax1.plot(epoch_nmor.times, trigger_average,
            color="blue", label="Trigger")
    ax1.plot(epoch_nmor.times, raw_dipole_nmor,
            color="orange", label="Raw Dipole")

    ax1.set_ylabel("Triggers (V)")
    ax1.set_ylim(-0.1, 1.2)

    # Right y-axis
    ax2 = ax1.twinx()

    ax2.plot(epoch_nmor.times,
            evoked_nmor.data[0] * 1e15,
            color="red",
            label="Evoked (nmor)")

    ax2.plot(epoch_fieldline.times,
            evoked_fieldline.data[0] * 1e15,
            color="green",
            label="Evoked (fieldline)")

    ax2.set_ylabel("Evoked Response (fT)")
    ax2.set_ylim(-30000, 20000)

    # Put legends in different corners
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(lines1 + lines2, labels1 + labels2)

    ax1.set_xlabel("Time (s)")
    ax1.set_title(f"Trigger and Evoked Responses - {subject_id}")
    ax1.set_xlim(epoch_nmor.times[0], epoch_nmor.times[-1])

    plt.tight_layout()
    plt.savefig(plot_folder / f"trigger_and_evoked_responses_{subject_id}.png")
    plt.close()


    # SImultaneous plots 2 : same as simultaneous plot 1, but zoomed in to the TMS pulse region, from -0.01 to 0.05 seconds
    CROP_TIME_START = -0.01
    CROP_TIME_END = 0.1
    cropped_nmor_epochs = epoch_nmor.copy().crop(tmin=CROP_TIME_START, tmax=CROP_TIME_END, include_tmax=True)
    cropped_fieldline_epochs = epoch_fieldline.copy().crop(tmin=CROP_TIME_START, tmax=CROP_TIME_END, include_tmax=True)
    cropped_trigger_data = cropped_nmor_epochs.get_data()[:, 1, :]  # trigger channel is channel 1 for nmor
    cropped_trigger_average = cropped_trigger_data.mean(axis=0)
    cropped_evoked_nmor = cropped_nmor_epochs.average()
    cropped_evoked_fieldline = cropped_fieldline_epochs.average()
    cropped_raw_dipole_nmor = cropped_nmor_epochs.get_data()[:, raw_dipole_channel_nmor, :].mean(axis=0)

    # plot the triggers on y1 axis, and evoked responses on y2 axes with different ranges, but same x axis
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Left y-axis
    ax1.plot(cropped_nmor_epochs.times, cropped_trigger_average,
            color="blue", label="Trigger")
    ax1.plot(cropped_nmor_epochs.times, cropped_raw_dipole_nmor,
            color="orange", label="Raw Dipole")

    ax1.set_ylabel("Triggers (V)")
    ax1.set_ylim(-0.1, 1.2)

    # Right y-axis
    ax2 = ax1.twinx()

    ax2.plot(cropped_nmor_epochs.times,
            cropped_evoked_nmor.data[0] * 1e15,
            color="red",
            label="Evoked (nmor)")

    ax2.plot(cropped_fieldline_epochs.times,
            cropped_evoked_fieldline.data[0] * 1e15,
            color="green",
            label="Evoked (fieldline)")

    ax2.set_ylabel("Evoked Response (fT)")
    ax2.set_ylim(-30000, 20000)

    # Put legends in different corners
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(lines1 + lines2, labels1 + labels2)

    ax1.set_xlabel("Time (s)")
    ax1.set_title(f"Trigger and Evoked Responses - {subject_id}")
    ax1.set_xlim(cropped_nmor_epochs.times[0], cropped_nmor_epochs.times[-1])

    plt.tight_layout()
    plt.savefig(plot_folder / f"trigger_and_evoked_responses_zoomed_{subject_id}.png")
    plt.close()
