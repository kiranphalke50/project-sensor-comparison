# purpose of this script : exponential decay after the TMS pulse in the fieldline sensor did not follow
# patter of what Harry's data showed. Also it was observed that the evoked response had a weird inflection 
# around the time TMS trigger was turned off. This script plots different evoked responses together
# for which the trigger time was varied to see if the inflection was due to the trigger time being too long or too short.
import os
from pathlib import Path
from matplotlib import pyplot as plt

import mne


# project folder (check if the BLUEBEAR environment variable is set to 1, only set when calling the script from .sh script on BlueBEAR)
bluebear = os.environ.get("BLUEBEAR", "0") == "1"
base_folder = (
    Path(r"/rds/projects/k/kowalcau-tms-opm-meg/project-sensor_comparison/data/test_fieldline_exp_decay_unknown_jump")
    if bluebear
    else Path(r"T:\project-sensor_comparison\data\test_fieldline_exp_decay_unknown_jump")
)
fl_digitial_trigger_only_filename = "20261215_171137_sub-dipole67Hz_file-testDigitalTrigOnly_raw.fif"
fl_analog_trigger_1sec_filename = "20261215_171857_sub-dipole67Hz_file-testAnalogTrig1sec_raw.fif"
fl_analog_trigger_500msec_filename = "20261215_174255_sub-dipole67Hz_file-testAnalogTrig500msec_raw.fif"

# constants
EPOCH_START = -0.3  # seconds
EPOCH_END = 2.0  # seconds

# process the digital only file
raw_digital_trigger_only = mne.io.read_raw_fif(
    base_folder / fl_digitial_trigger_only_filename,
    preload=True,
)
events = mne.find_events(
    raw_digital_trigger_only,
    stim_channel="di32",
    consecutive=True,
    min_duration=0.001,
    verbose=False,
)
event_dict = {"tms_pulse": 8}
epochs = mne.Epochs(
    raw_digital_trigger_only,
    events,
    event_id=event_dict,
    tmin=EPOCH_START,
    tmax=EPOCH_END,
    baseline=(1.5, 1.9),  # baseline correction applied to the post-TMS period, recharge delay set to 2sec so baseline is taken from 1.5-1.9sec after TMS pulse
    preload=True,
)
tms_epochs_digtrig = epochs["tms_pulse"]
tms_evoked_digtrig = tms_epochs_digtrig.average()
average_digital_trigger_data = tms_epochs_digtrig.get_data()[:, 0, :].mean(axis=0)  # average across epochs for the magnetometer channel (channel_idx=0)

# process the analog trigger 1 sec file
raw_analog_trigger_1sec = mne.io.read_raw_fif(
    base_folder / fl_analog_trigger_1sec_filename,
    preload=True,
)
events = mne.find_events(
    raw_analog_trigger_1sec,
    stim_channel="ai113",
    consecutive=True,
    min_duration=0.001,
    verbose=False,
)
event_dict = {"tms_pulse": 4}
epochs = mne.Epochs(
    raw_analog_trigger_1sec,
    events,
    event_id=event_dict,
    tmin=EPOCH_START,
    tmax=EPOCH_END,
    baseline=(1.5, 1.9),  # baseline correction applied to the post-TMS period, recharge delay set to 2sec so baseline is taken from 1.5-1.9sec after TMS pulse
    preload=True,
)
tms_epochs_1sec = epochs["tms_pulse"]
tms_evoked_1sec = tms_epochs_1sec.average()
average_analog_trigger_1sec_data = tms_epochs_1sec.get_data()[:, 0, :].mean(axis=0)  # average across epochs for the magnetometer channel (channel_idx=0)

# process the analog trigger 500 msec file
raw_analog_trigger_500msec = mne.io.read_raw_fif(
    base_folder / fl_analog_trigger_500msec_filename,
    preload=True,
)
events = mne.find_events(
    raw_analog_trigger_500msec,
    stim_channel="ai113",
    consecutive=True,
    min_duration=0.001,
    verbose=False,
)
event_dict = {"tms_pulse": 4}
epochs = mne.Epochs(
    raw_analog_trigger_500msec,
    events,
    event_id=event_dict,
    tmin=EPOCH_START,
    tmax=EPOCH_END,
    baseline=(1.5, 1.9),  # baseline correction applied to the post-TMS period, recharge delay set to 2sec so baseline is taken from 1.5-1.9sec after TMS pulse
    preload=True,
)
tms_epochs_500msec = epochs["tms_pulse"]
tms_evoked_500msec = tms_epochs_500msec.average()
average_analog_trigger_500msec_data = tms_epochs_500msec.get_data()[:, 0, :].mean(axis=0)  # average across epochs for the magnetometer channel (channel_idx=0)

# plot triggers and respective evoked responses on alternative y axes to show the difference in amplitude and decay pattern
# figure 1
fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(
    tms_evoked_digtrig.times, average_digital_trigger_data, label="Digital Trigger", color="blue"
)
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Trigger", color="blue")
ax1.tick_params(axis='y', labelcolor="blue")
ax1.set_ylim(-0.2, 1.2)

ax2 = ax1.twinx()
ax2.plot(tms_evoked_digtrig.times, tms_evoked_digtrig.data[0] * 1e15, label="Evoked response", color="orange")
ax2.set_ylabel("Evoked Response Amplitude (fT)", color="orange")
ax2.tick_params(axis='y', labelcolor="orange")
ax2.set_ylim(-30000, 20000)

ax1.set_title("Evoked Responses to trigger type : Digital Trigger")
ax1.set_xlabel("Time (s)")
ax1.set_xlim(EPOCH_START, EPOCH_END)
plt.savefig(base_folder / "evoked_responses_digital_trigger.png")
plt.close()

# figure 2
fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(
    tms_evoked_1sec.times, average_analog_trigger_1sec_data, label="Analog Trigger (1 sec)", color="green"
)
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Trigger", color="green")
ax1.tick_params(axis='y', labelcolor="green")
ax1.set_ylim(-0.2, 1.2)

ax2 = ax1.twinx()
ax2.plot(tms_evoked_1sec.times, tms_evoked_1sec.data[0] * 1e15, label="Evoked response", color="red")
ax2.set_ylabel("Evoked Response Amplitude (fT)", color="red")
ax2.tick_params(axis='y', labelcolor="red")
ax2.set_ylim(-30000, 20000)

ax1.set_title("Evoked Responses to trigger type : Analog Trigger (1 sec)")
ax1.set_xlabel("Time (s)")
ax1.set_xlim(EPOCH_START, EPOCH_END)
plt.savefig(base_folder / "evoked_responses_analog_trigger_1sec.png")
plt.close()

# figure 3
fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(
    tms_evoked_500msec.times, average_analog_trigger_500msec_data, label="Analog Trigger (500 ms)", color="purple"
)
ax1.set_xlabel("Time (s)")
ax1.set_ylabel("Trigger", color="purple")
ax1.tick_params(axis='y', labelcolor="purple")
ax1.set_ylim(-0.2, 1.2)

ax2 = ax1.twinx()
ax2.plot(tms_evoked_500msec.times, tms_evoked_500msec.data[0] * 1e15, label="Evoked response", color="orange")
ax2.set_ylabel("Evoked Response Amplitude (fT)", color="orange")
ax2.tick_params(axis='y', labelcolor="orange")
ax2.set_ylim(-30000, 20000)

ax1.set_title("Evoked Responses to trigger type : Analog Trigger (500 ms)")
ax1.set_xlabel("Time (s)")
ax1.set_xlim(EPOCH_START, EPOCH_END)
plt.savefig(base_folder / "evoked_responses_analog_trigger_500msec.png")
plt.close()
