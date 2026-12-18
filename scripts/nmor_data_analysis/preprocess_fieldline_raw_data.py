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

import mne

# import helper functions from other scripts in the same folder

# constants
EPOCH_START = -0.3  # seconds
EPOCH_END = 2.0  # seconds


# fieldline sensor constants
CHANNEL_ID = 3  # channel_idx=0 corresponds to "gradiometer" channel
STIM_CHANNEL = "ai113"  # stim channel name in the raw data, another option is "di32"
EVENT_ID = (
    4  # event_id for TMS pulse in the stim channel, for "di32" channel event id is 8
)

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
# input : base/data/subject/meg/**dipoleTMS*fieldline*_raw.fif
# output : base/derivatives/subject/evoked_response and base/derivatives/subject/figures
for subject in subject_list:
    subject_meg_folder = base_folder / "data" / subject / "meg"
    subject_output_folder = base_folder / "derivatives" / subject
    os.makedirs(subject_output_folder, exist_ok=True)

    if not subject_meg_folder.exists():
        print(f"Subject meg folder does not exist: {subject_meg_folder}")
        continue

    # look for files containing "dipoleTMS" and "fieldline" in the filename and ending with "_raw.fif"
    meg_data_files = list(subject_meg_folder.glob("*dipoleTMS*fieldline*_raw.fif"))

    if not meg_data_files:
        print(f"No fieldline dipoleTMS MEG files found for subject: {subject}")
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
        events = mne.find_events(
            raw,
            stim_channel=STIM_CHANNEL,
            consecutive=True,
            min_duration=0.001,
            verbose=False,
        )
        event_dict = {"tms_pulse": EVENT_ID}

        # Generate epochs from the raw data based on the events found, with a specified time window around each event
        # Baseline correction is applied using the time window from 1.5 to 1.9 seconds after the event (because pre-TMS period is contaminated by TMS recharge artefact)
        epochs = mne.Epochs(
            raw,
            events,
            event_id=event_dict,
            tmin=EPOCH_START,
            tmax=EPOCH_END,
            baseline=(1.5, 1.9),  # baseline correction applied to the post-TMS period, recharge delay set to 2sec so baseline is taken from 1.5-1.9sec after TMS pulse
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
