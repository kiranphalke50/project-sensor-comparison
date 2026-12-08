from matplotlib import pyplot as plt


def plot_raw_epochs_10x10(
    epochs,
    c_id=0,
    tmin=0,
    tmax=0,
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
                    cropped_epochs.times, cropped_epochs.get_data()[idx, c_id, :] * 1e15
                )
                axes[i, j].axis("tight")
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
    averaged_epoch_data = cropped_epochs.average().get_data()  # 1 x number of time points
    fig, ax = plt.subplots(figsize=(10, 6))
    for epoch in single_epoch_data:
        ax.plot(cropped_epochs.times, epoch * 1e15, color="lightgray", alpha=0.5)
    ax.plot(
        cropped_epochs.times,
        averaged_epoch_data[0] * 1e15,
        color="red",
        linewidth=2,
        label="Average",
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (fT)")
    plt.axis("tight")
    plt.legend()

    # save the plot in the subject output folder
    plt.savefig(plot_folder / f"{filename}.png")
    plt.close()
