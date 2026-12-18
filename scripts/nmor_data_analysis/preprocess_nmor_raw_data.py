# script to process raw data collected on the NMOR-OPM sensor - in an empty room - with TMS clicks
# contains only single channel OPM data, thus preprocessing includes:
# 1. load data
# 2. cant apply HFC because no location information is available for single channel OPM data
# 3. cant apply ICA because currently no human participant is involved in the experiment, thus no artifacts are expected, also a single sensor cannot be used for ICA decomposition
# 4. epoch data - around TMS clicks
# 5. TMS artefact handling - needs to be done in time domain, before any kind of brain-like preprocessing steps
#    Masking the pulse till 5-10ms (exact time to be found after several rounds) - could be as early as 8ms such that the TMS click has entered its decay phase
#    Fitting exponential decay function to the TMS artefact and subtracting it from the data
#    NOTE : Fitting exponential first because TMS artefact is best explained by an exponential decay (confirmed visually after plotting the average epochs).
#           Using polynomial detrending first may remove part of exponential drift as well as dipole signal (exponential is less likely to do that
#           since exponential function has only 3 parameters, whereas 4th order polynomial will have 5 parameters that can potentially explain more part of the dipole/brain signal also).
#    Applying polynomial detrending to the data to remove any slow drifts in the data
#    Interpolating the data to fill in the masked TMS pulse region before proceeding to TFR analysis (not implemented yet)
# 6. filter data - bandpass filter between 3-40Hz and notch filter at 50Hz and its harmonics to see how the TMS clicks look like in the frequency range of interest
# 7. After every step, plot the time-domain data and TFRs to see the effect of each step
# 8. Once recoverability metric script is ready - plot dipole recoverability after each step of preprocessing

import os
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

from utils_preprocess import (
    remove_tms_exp_decay,
    poly_detrend_epochs,
)
from utils_plot import (
    plot_single_epoch_with_average,
    plot_raw_epochs_10x10,
)

# constants
EPOCH_START = -0.3  # seconds
EPOCH_END = 2.0  # seconds
TMS_MASK_START = 0  # seconds - start of TMS artefact masking
TMS_MASK_END = 0.010  # seconds - end of TMS artefact masking
TMS_EXP_FIT_DURATION = 0.1  # seconds - NOTE : specifying start and end once again caused a bug where first sample of the masked epoch was getting left out of the exp correction
INTERPOLATION_START = (
    TMS_MASK_START - 0.050
)  # seconds - start of interpolation to fill in the masked TMS pulse region
INTERPOLATION_END = (
    TMS_MASK_END + 0.050
)  # seconds - end of interpolation to fill in the masked TMS pulse region
DETRENDING_POLY_ORDER = 2  # order of polynomial for detrending
FMIN_TFR = 3  # Hz - minimum frequency for TFR analysis
FMAX_TFR = 40  # Hz - maximum frequency for TFR analysis

# NMOR sensor constants
CHANNEL_ID = 0 # channel_idx=0 corresponds to "gradiometer" channel
STIM_CHANNEL = "trigin1"  # stim channel name in the raw data
EVENT_ID = 1 # event_id for TMS pulse in the stim channel

# project folder (check if the BLUEBEAR environment variable is set to 1, only set when calling the script from .sh script on BlueBEAR)
bluebear = os.environ.get("BLUEBEAR", "0") == "1"
base_folder = (
    Path(r"/rds/projects/k/kowalcau-tms-opm-meg/project-sensor_comparison")
    if bluebear
    else Path(r"T:\project-sensor_comparison")
)

# subject list - activate all dipoles after debugging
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

# special keyword to find in the filename
condition_keyword = "nmor4"

# input/output paths
# input : base/data/subject/meg/**dipoleTMS*nmor*_raw.fif
# output : base/derivatives/subject/evoked_response and base/derivatives/subject/figures
for subject in subject_list:
    subject_meg_folder = base_folder / "data" / subject / "meg"
    subject_output_folder = base_folder / "derivatives" / subject
    os.makedirs(subject_output_folder, exist_ok=True)

    if not subject_meg_folder.exists():
        print(f"Subject meg folder does not exist: {subject_meg_folder}")
        continue

    # look for files containing "dipoleTMS" and "nmor" in the filename and ending with "_raw.fif"
    meg_data_files = list(subject_meg_folder.glob("*dipoleTMSwithPUC*nmor*_raw.fif"))

    if not meg_data_files:
        print(f"No nmor dipoleTMS MEG files found for subject: {subject}")
        continue

    # process all the MEG files for the subject
    for meg_data_file in meg_data_files:
        # check if the MEG file contains the special keyword
        if condition_keyword not in meg_data_file.name:
            print(f"Skipping MEG data file (does not contain '{condition_keyword}'): {meg_data_file}")
            continue

        print(f"Processing MEG data file: {meg_data_file}")

        # extract the filename without extension to use for output plot filename
        meg_data_filename = os.path.basename(meg_data_file).split(".")[0]

        # Create plot and results folders for the subject if they don't exist
        plot_folder = subject_output_folder / "figures"
        plot_folder.mkdir(parents=True, exist_ok=True)
        evoked_response_folder = subject_output_folder / "evoked_response"
        evoked_response_folder.mkdir(parents=True, exist_ok=True)

        raw = mne.io.read_raw_fif(meg_data_file, preload=True)
        print(raw.info)

        # Find events
        events = mne.find_events(raw, stim_channel=STIM_CHANNEL, consecutive=True, min_duration=0.001, verbose=False)
        event_dict = {"tms_pulse": EVENT_ID}

        # Generate epochs from the raw data based on the events found, with a specified time window around each event
        # Baseline correction is applied using the time window from 1.5 to 1.9 seconds after the event (because pre-TMS period is contaminated by TMS recharge artefact)
        epochs = mne.Epochs(
            raw,
            events,
            event_id=event_dict,
            tmin=EPOCH_START,
            tmax=EPOCH_END,
            baseline=(1.5, 1.9), # baseline correction applied to the post-TMS period, recharge delay set to 2sec so baseline is taken from 1.5-1.9sec after TMS pulse
            preload=True,
        )
        tms_epochs_orig = epochs["tms_pulse"]
        tms_evoked_orig = tms_epochs_orig.average()

        # save epochs and evoked to a file in the subject_output_folder/evoked_response folder
        tms_epochs_orig.save(
            evoked_response_folder / f"{meg_data_filename}_orig-epo.fif",
            overwrite=True,
        )
        tms_evoked_orig.save(
            evoked_response_folder / f"{meg_data_filename}_orig-ave.fif",
            overwrite=True,
        )

        # Plot all single epochs with the averaged epoch overlaid in bold
        plot_single_epoch_with_average(
            tms_epochs_orig,
            c_id=CHANNEL_ID,
            tmin=EPOCH_START,
            tmax=EPOCH_END,
            title="Single Epochs with Average - Uncorrected, uncropped, unfiltered",
            plot_folder=plot_folder,
            filename=f"{meg_data_filename}_single_epochs_with_evoked_orig",
            bluebear=bluebear,
        )

        # plot all epochs in 10x10 grid to see the TMS pulse clearly
        plot_raw_epochs_10x10(
            tms_epochs_orig,
            c_id=CHANNEL_ID,
            tmin=EPOCH_START,
            tmax=0.1,
            title="TMS Pulse",
            plot_folder=plot_folder,
            filename=f"raw_TMS_pulse_per_epoch_{meg_data_filename}",
            bluebear=bluebear
        )

        # # Obtain peak of the TMS artefact in each epoch and plot a histogram (helpful in choosing the TMS_MASK_END time for masking the TMS pulse)
        # # TMS_MASK_END should be chosen such that the TMS pulse has entered its decay phase, and the peak of the TMS artefact should be within the masked region
        # # but without masking too much of the dipole signal (which is expected to start around 10ms after the TMS pulse)
        # tms_peak_times = []
        # single_epoch_data = tms_epochs_orig.get_data()[
        #     :, CHANNEL_ID, :
        # ]  # number of epochs x number of time points
        # for epoch in single_epoch_data:
        #     peak_idx = np.argmax(np.abs(epoch))
        #     peak_time = tms_epochs_orig.times[peak_idx]
        #     tms_peak_times.append(peak_time)

        # # Plot a histogram of the TMS artefact peaks
        # plt.figure()
        # plt.hist(tms_peak_times, bins=20, alpha=0.7, color="blue")
        # plt.xlabel("Peak Time (s)")
        # plt.ylabel("Frequency")
        # plt.title("Distribution of TMS Artefact Peaks")
        # plt.savefig(plot_folder / f"{meg_data_filename}_tms_peak_times.png")
        # plt.close()

        # # Crop the epochs to mask the TMS pulse for further analysis
        # tms_epochs_orig_masked = tms_epochs_orig.copy().crop(
        #     tmin=TMS_MASK_END, tmax=EPOCH_END, include_tmax=True
        # )
        # tms_evoked_orig_masked = tms_epochs_orig_masked.average()
        # tms_epochs_orig_masked.save(
        #     evoked_response_folder / f"{meg_data_filename}_TMSmasked-epo.fif",
        #     overwrite=True,
        # )
        # tms_evoked_orig_masked.save(
        #     evoked_response_folder / f"{meg_data_filename}_TMSmasked-ave.fif",
        #     overwrite=True,
        # )

        # # fit exponential decay function to the TMS artefact and subtract it from the data
        # # NOTE : only pass masked epochs to the exp correction function because the first sample should be the one after the masked TMS pulse
        # tms_epochs_exp_corrected, exp_fit_r2, exp_fit_tau = remove_tms_exp_decay(
        #     tms_epochs_orig_masked, c_id=CHANNEL_ID, fit_duration=TMS_EXP_FIT_DURATION, bluebear=bluebear)
        # tms_evoked_exp_corrected = tms_epochs_exp_corrected.average()
        # tms_epochs_exp_corrected.save(
        #     evoked_response_folder
        #     / f"{meg_data_filename}_TMSmasked_expcorrected-epo.fif",
        #     overwrite=True,
        # )
        # tms_evoked_exp_corrected.save(
        #     evoked_response_folder
        #     / f"{meg_data_filename}_TMSmasked_expcorrected-ave.fif",
        #     overwrite=True,
        # )

        # # save the exponential fit quality metrics dictionary to a npz file in the subject_output_folder/evoked_response folder
        # np.savez(
        #     evoked_response_folder
        #     / f"{meg_data_filename}_TMSmasked_expcorrected_fit_metrics.npz",
        #     r2=exp_fit_r2,
        #     tau=exp_fit_tau,
        # )

        # # plot a histogram of the exponential fit quality metrics for the current subject and save it to the subject_output_folder/figures folder
        # fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        # axes[0].hist(exp_fit_r2, bins=20, color="blue", alpha=0.7)
        # axes[0].set_title("Quality of Exponential Fit (R^2)")
        # axes[0].set_xlabel("R^2")
        # axes[0].set_ylabel("Frequency")

        # axes[1].hist(exp_fit_tau, bins=20, color="red", alpha=0.7)
        # axes[1].set_title("Exponential Tail Decay Time Constant (Tau)")
        # axes[1].set_xlabel("Decay Time Constant (s)")
        # axes[1].set_ylabel("Frequency")

        # plt.tight_layout()
        # plt.savefig(
        #     plot_folder / f"{meg_data_filename}_TMSmasked_expcorrected_fit_metrics.png",
        #     dpi=300,
        #     bbox_inches="tight",
        # )
        # plt.close()

        # # plot all single epochs after exponential decay correction with the averaged epoch overlaid in bold (first 50msec)
        # plot_single_epoch_with_average(
        #     tms_epochs_exp_corrected.copy().crop(tmin=TMS_MASK_END, tmax=TMS_MASK_END+50e-3, include_tmax=True),
        #     c_id=CHANNEL_ID,
        #     tmin=EPOCH_START,
        #     tmax=EPOCH_END,
        #     title=f"Single Epochs with Average - Exponential Decay Corrected - {TMS_MASK_END}-{TMS_MASK_END+50e-3}sec",
        #     plot_folder=plot_folder,
        #     filename=f"{meg_data_filename}_single_epochs_with_evoked_expcorrected_zoomed",
        #     bluebear=bluebear,
        # )

        # # plot all single epochs after exponential decay correction with the averaged epoch overlaid in bold (entire epoch)
        # plot_single_epoch_with_average(
        #     tms_epochs_exp_corrected.copy().crop(tmin=TMS_MASK_END, tmax=EPOCH_END, include_tmax=True),
        #     c_id=CHANNEL_ID,
        #     tmin=EPOCH_START,
        #     tmax=EPOCH_END,
        #     title=f"Single Epochs with Average - Exponential Decay Corrected - {TMS_MASK_END}-{EPOCH_END}sec",
        #     plot_folder=plot_folder,
        #     filename=f"{meg_data_filename}_single_epochs_with_evoked_expcorrected",
        #     bluebear=bluebear,
        # )

        # # 10x10 plot : plot the epochs after exponential decay correction in a 10x10 grid to see how the TMS pulse looks like after correction
        # plot_raw_epochs_10x10(
        #     tms_epochs_exp_corrected,
        #     c_id=CHANNEL_ID,
        #     tmin=TMS_MASK_END+0.001,
        #     tmax=EPOCH_END,
        #     title=f"Single epochs After TMS masking and Exponential Decay Correction : {TMS_MASK_END}-{EPOCH_END}sec",
        #     plot_folder=plot_folder,
        #     filename=f"expcorrected_epochs_{meg_data_filename}",
        #     bluebear=bluebear
        # )
        # plot_raw_epochs_10x10(
        #     tms_epochs_exp_corrected,
        #     c_id=CHANNEL_ID,
        #     tmin=TMS_MASK_END,
        #     tmax=TMS_MASK_END+50e-3,  # plot only the first 200ms after TMS masking to see the post-TMS period clearly
        #     title=f"Single epochs After TMS masking and Exponential Decay Correction : {TMS_MASK_END}-{TMS_MASK_END+50e-3}sec",
        #     plot_folder=plot_folder,
        #     filename=f"expcorrected_epochs_zoomed_{meg_data_filename}",
        #     bluebear=bluebear
        # )

        # # fit polynomial of order DETRENDING_POLY_ORDER to the data and subtract it from the data
        # tms_epochs_detrended = poly_detrend_epochs(
        #     tms_epochs_exp_corrected, order=DETRENDING_POLY_ORDER, c_id=CHANNEL_ID
        # )
        # tms_evoked_detrended = tms_epochs_detrended.average()
        # tms_epochs_detrended.save(
        #     evoked_response_folder
        #     / f"{meg_data_filename}_TMSmasked_expcorrected_detrended-epo.fif",
        #     overwrite=True,
        # )
        # tms_evoked_detrended.save(
        #     evoked_response_folder
        #     / f"{meg_data_filename}_TMSmasked_expcorrected_detrended-ave.fif",
        #     overwrite=True,
        # )

        # # # interpolate the data to fill in the masked TMS pulse region before proceeding to TFR analysis
        # # interpolation_times_pre_tms_mask = (tms_epochs_orig.times >= INTERPOLATION_START) & (
        # #     tms_epochs_orig.times < TMS_MASK_START
        # # )
        # # interpolation_times_post_tms_mask = (tms_epochs_orig.times > TMS_MASK_END) & (
        # #     tms_epochs_orig.times <= INTERPOLATION_END
        # # )
        # # epoch_orig_pre_tms_mask = tms_epochs_orig.get_data()[:, CHANNEL_ID, interpolation_times_pre_tms_mask]
        # # epoch_orig_post_tms_mask = tms_epochs_detrended.get_data()[:, CHANNEL_ID, interpolation_times_post_tms_mask]
        # # tms_epochs_interpolated = tms_epochs_orig.copy()

        # # filter the evoked response between 3-40Hz to see how the TMS clicks look like in the frequency range of interest
        # # plot time domain and frequency domain responses for 3 cases - original, exponential fitted, and detrended
        # tms_epochs_expcorrected_filtered = tms_epochs_exp_corrected.copy().filter(
        #     l_freq=FMIN_TFR, h_freq=FMAX_TFR, fir_design="firwin"
        # )
        # tms_evoked_expcorrected_filtered = tms_epochs_expcorrected_filtered.average()
        # tms_epochs_filtered = tms_epochs_detrended.copy().filter(
        #     l_freq=FMIN_TFR, h_freq=FMAX_TFR, fir_design="firwin"
        # )
        # tms_evoked_filtered = tms_epochs_filtered.average()

        # # Compute required TFRs
        # tfr_unfiltered = mne.time_frequency.tfr_morlet(
        #     tms_evoked_orig,
        #     freqs=np.arange(FMIN_TFR, FMAX_TFR, 1),
        #     return_itc=False,
        #     n_cycles=2,
        #     average=True,
        # )
        # tfr_expcorrected_filtered = mne.time_frequency.tfr_morlet(
        #     tms_evoked_expcorrected_filtered,
        #     freqs=np.arange(FMIN_TFR, FMAX_TFR, 1),
        #     return_itc=False,
        #     n_cycles=2,
        #     average=True,
        # )
        # tfr_cropped_filtered = mne.time_frequency.tfr_morlet(
        #     tms_evoked_filtered,
        #     freqs=np.arange(FMIN_TFR, FMAX_TFR, 1),
        #     return_itc=False,
        #     n_cycles=2,
        #     average=True,
        # )

        # # Subplot the evoked response and the TFR - for the unfiltered, uncropped, and uncorrected averaged epoch
        # fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        # axes[0, 0].plot(
        #     tms_evoked_orig.times, tms_evoked_orig.data.T * 1e15, color="red"
        # )
        # axes[0, 0].set_title("TMS Evoked Response - Unfiltered, Uncropped, Uncorrected")
        # axes[0, 0].set_xlabel("Time (s)")
        # axes[0, 0].set_ylabel("Amplitude (fT)")
        # axes[0, 0].set_xlim([0, 2])
        # axes[0, 0].set_ylim(
        #     [-2000, 2000]
        # )  # in fT, to ensure that the TMS pulse and the dipole are visible in the plot
        # axes[1, 0].pcolormesh(
        #     tfr_unfiltered.times,
        #     tfr_unfiltered.freqs,
        #     tfr_unfiltered.data[0],
        #     shading="auto",
        #     cmap="RdBu_r",
        # )
        # axes[1, 0].set_title(
        #     "TMS Evoked Response - TFR - Unfiltered, Uncropped, Uncorrected"
        # )
        # axes[1, 0].set_xlabel("Time (s)")
        # axes[1, 0].set_ylabel("Frequency (Hz)")
        # axes[1, 0].set_xlim([0, 2])

        # # Subplot the evoked response and the TFR - after cropping and filtering but after exponential decay correction
        # # Subplot the evoked response and the TFR - after cropping and filtering
        # axes[0, 1].plot(
        #     tms_evoked_expcorrected_filtered.times,
        #     tms_evoked_expcorrected_filtered.data.T * 1e15,
        #     color="red",
        # )
        # axes[0, 1].set_title(
        #     f"TMS Evoked after expcorrection - {TMS_MASK_END}-{EPOCH_END}sec - {FMIN_TFR}-{FMAX_TFR}Hz"
        # )
        # axes[0, 1].set_xlabel("Time (s)")
        # axes[0, 1].set_ylabel("Amplitude (fT)")
        # axes[0, 1].set_ylim([-2000, 2000])
        # axes[0, 1].set_xlim([0, 2])
        # axes[1, 1].pcolormesh(
        #     tfr_expcorrected_filtered.times,
        #     tfr_expcorrected_filtered.freqs,
        #     tfr_expcorrected_filtered.data[0],
        #     shading="auto",
        #     cmap="RdBu_r",
        # )
        # axes[1, 1].set_title(
        #     f"TMS Evoked after expcorrection - TFR - {TMS_MASK_END}-{EPOCH_END}sec - {FMIN_TFR}-{FMAX_TFR}Hz"
        # )
        # axes[1, 1].set_xlabel("Time (s)")
        # axes[1, 1].set_ylabel("Frequency (Hz)")
        # axes[1, 1].set_xlim([-0.1, 2])

        # # Subplot the evoked response and the TFR - after cropping and filtering and detrending
        # axes[0, 2].plot(
        #     tms_evoked_filtered.times,
        #     tms_evoked_filtered.data.T * 1e15,
        #     color="red",
        # )
        # axes[0, 2].set_title(
        #     f"TMS Evoked after detrending - {TMS_MASK_END}-{EPOCH_END}sec - {FMIN_TFR}-{FMAX_TFR}Hz"
        # )
        # axes[0, 2].set_xlabel("Time (s)")
        # axes[0, 2].set_ylabel("Amplitude (fT)")
        # axes[0, 2].set_ylim([-2000, 2000])
        # axes[0, 2].set_xlim([0, 2])
        # axes[1, 2].pcolormesh(
        #     tfr_cropped_filtered.times,
        #     tfr_cropped_filtered.freqs,
        #     tfr_cropped_filtered.data[0],
        #     shading="auto",
        #     cmap="RdBu_r",
        # )
        # axes[1, 2].set_title(
        #     f"TMS Evoked after detrending - TFR - {TMS_MASK_END}-{EPOCH_END}sec - {FMIN_TFR}-{FMAX_TFR}Hz"
        # )
        # axes[1, 2].set_xlabel("Time (s)")
        # axes[1, 2].set_ylabel("Frequency (Hz)")
        # axes[1, 2].set_xlim([-0.1, 2])
        # plt.tight_layout()
        # # plt.show()

        # # save the plot in the subject output folder
        # plt.savefig(plot_folder / f"{meg_data_filename}_evoked_response_plot.png")
        # plt.close()
