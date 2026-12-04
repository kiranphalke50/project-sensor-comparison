import numpy as np
from scipy.optimize import curve_fit
from matplotlib import pyplot as plt

def exp_func(t, a, b, c):
    return a * np.exp(-b * t) + c


def remove_tms_exp_decay(epochs, c_id=None, fit_duration=None, bluebear=False):
    """
    Fit and remove TMS exponential decay artefact.

    Parameters
    ----------
    epochs : mne.Epochs
        Epochs after TMS pulse masking.
    
    c_id : int
        Channel index to use for fitting the exponential decay function. Default is 0 (first channel).

    fit_duration : float
        Duration of the TMS artefact to fit the exponential decay function, in seconds.

    Returns
    -------
    epochs_corrected : mne.Epochs
        Epochs with fitted exponential decay removed.
    """
    # create a cpy of the epochs which will be returned after exponential decay correction
    epochs_corrected = epochs.copy()

    # get the data and times from the epochs
    data = epochs_corrected.get_data()  # (n_epochs, n_channels, n_times)
    times = epochs_corrected.times

    # NOTE : only pass masked epochs to the exp correction function because the first sample should be the one after the masked TMS pulse
    # restrict time idx to the fit window
    fit_idx = np.where(times <= times[0] + fit_duration)[0]

    t_fit = times[fit_idx]
    t_fit = t_fit - t_fit[0]

    # identify the last idx of the fit window and the first idx after the fit window for offset calculation
    end_fit_idx = fit_idx[-1]
    after_fit_idx = end_fit_idx + 1 if end_fit_idx + 1 < len(times) else end_fit_idx

    # initialize arrays to store fit quality metrics
    exp_fit_r2 = np.zeros(data.shape[0])
    exp_fit_tau = np.zeros(data.shape[0])
    n_success = 0

    for ep in range(data.shape[0]):
        y_orig = data[ep, c_id, :]  # original data for the epoch
        y = data[ep, c_id, fit_idx]

        try:
            p0 = (
                y[0] - y[-1],  # amplitude
                20,  # decay rate
                y[-1],  # asymptote
            )

            popt, _ = curve_fit(
                exp_func,
                t_fit,
                y,
                p0=p0,
                maxfev=10000,
            )

            fit_curve = exp_func(t_fit, *popt)
            # subtract the fitted exponential decay from the original data in the fit window
            data[ep, c_id, fit_idx] -= fit_curve

            # adjust the offset of the data after the fit window to match the last value of the corrected fit window
            offset = data[ep, c_id, end_fit_idx] - data[ep, c_id, after_fit_idx]
            data[ep, c_id, after_fit_idx:] += offset

            # calculate fit quality metric
            residuals = y - fit_curve
            ss_res = np.sum(residuals**2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r_squared = 1 - (ss_res / ss_tot)
            exp_fit_r2[ep] = r_squared
            exp_fit_tau[ep] = 1 / popt[1]
            n_success += 1

            # debug
            # only if the script is run locally, not on BlueBEAR, to avoid plotting in a headless environment
            # if not bluebear:
            #     # plot the original data, fitted curve, and corrected data for the fit window
            #     plt.figure()
            #     plt.plot(t_fit, y, label="Original")
            #     plt.plot(t_fit, fit_curve, label="Fitted")
            #     plt.plot(t_fit, data[ep, 0, fit_idx], label="Corrected")
            #     plt.legend()
            #     plt.show()

            #     # plot the original data, fitted curve, and corrected data for the entire epoch
            #     fitted_curve_for_entire_epoch = np.zeros_like(data[ep, 0, :])
            #     fitted_curve_for_entire_epoch[fit_idx] = fit_curve
            #     fitted_curve_for_entire_epoch[after_fit_idx:] = -offset  # extend the fitted curve to the rest of the epoch with the offset applied
            #     plt.figure()
            #     plt.plot(times, y_orig, label="Original")
            #     plt.plot(times, fitted_curve_for_entire_epoch, label="Fitted")
            #     plt.plot(times, data[ep, 0, :], label="Corrected")
            #     plt.legend()
            #     plt.show()
            # debug

        except RuntimeError:
            continue

    epochs_corrected._data = data
    print(f"Exponential fit successful for {n_success}/{data.shape[0]} epochs")
    return epochs_corrected, exp_fit_r2, exp_fit_tau


def poly_detrend_epochs(epochs, order=2, c_id=0):
    """Detrend each epoch/channel with a polynomial fit of given order."""
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    times = epochs.times
    t = times - times[0]  # make time start at 0 for numerical stability

    detrended = np.empty_like(data)

    for ep in range(data.shape[0]):
        y = data[ep, c_id, :]  # assuming single channel data
        # fit polynomial of given order
        coeffs = np.polyfit(t, y, order)
        trend = np.polyval(coeffs, t)
        detrended[ep, c_id, :] = y - trend

    # put back into Epochs object
    epochs_detrended = epochs.copy()
    epochs_detrended._data = detrended
    return epochs_detrended


def interpolate_epochs(pre_mask_data, post_mask_data):
    # Placeholder for interpolation logic
    pass