# src/plotting.py
import matplotlib.pyplot as plt
import pandas as pd
from IPython import get_ipython

from src.data_processing import DataSet


def plot_xy_profiles(*args, tolerance_z_axis=0, save_path=None):
    """
    Plot XY profiles for multiple Z coordinates from one or more DataSet instances.

    Args:
    - *args: Pairs of DataSet instances and lists of Z coordinates to plot profiles for.
             Example: data_set1, z_coords=[0.2, 0.4], data_set2, z_coords=[0.5, 0.7]
    - save_path (str, optional): Path to save the plot. If None, the plot is not saved.

    Returns:
    - None
    """
    plt.figure(figsize=(10, 6))

    # Iterate through pairs of DataSet instances and their corresponding Z coordinates
    for i in range(0, len(args), 2):
        dataset = args[i]
        z_coords = args[i + 1]

        for z_coord in z_coords:
            z_coord = dataset.get_closest_z_value(z_coord)
            df_filtered = dataset.df[
                (dataset.df['z'] >= z_coord - tolerance_z_axis) & (dataset.df['z'] <= z_coord + tolerance_z_axis)]

            # Display short info about the filtered DataFrame
            print(
                f"Z={z_coord} +/- {tolerance_z_axis} from {dataset.filename}: Total number of plotted points: {len(df_filtered)}")

            plt.plot(df_filtered['x'], df_filtered['y'], label=f'Z={z_coord} ({dataset.filename})')

    plt.title('XY Profiles')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path)

    plt.show()


def plot_zy_profiles(*args, tolerance_x_axis=0, save_path=None):
    """
    Plot ZY profiles for multiple X coordinates from one or more DataSet instances.

    Args:
    - *args: Pairs of DataSet instances and lists of X coordinates to plot profiles for.
             Example: data_set1, x_coords=[0, 0.5], data_set2, x_coords=[0.2, 0.4]
    - save_path (str, optional): Path to save the plot. If None, the plot is not saved.

    Returns:
    - None
    """
    plt.figure(figsize=(10, 6))

    # Iterate through pairs of DataSet instances and their corresponding X coordinates
    for i in range(0, len(args), 2):
        dataset = args[i]
        x_coords = args[i + 1]

        for x_coord in x_coords:
            x_coord = dataset.get_closest_x_value(x_coord)
            df_filtered = dataset.df[
                (dataset.df['x'] >= x_coord - tolerance_x_axis) & (dataset.df['x'] <= x_coord + tolerance_x_axis)]

            # Display short info about the filtered DataFrame
            print(
                f"X={x_coord} +/- {tolerance_x_axis} from {dataset.filename}: Total number of plotted points: {len(df_filtered)}")

            plt.plot(df_filtered['z'], df_filtered['y'], label=f'X={x_coord} ({dataset.filename})')

    plt.title('ZY Profiles')
    plt.xlabel('Z')
    plt.ylabel('Y')
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path)

    plt.show()


def interactive_plot_setup():
    """
    Setup interactive plotting in Jupyter notebook.

    This function enables interactive plotting in Jupyter by using the %matplotlib notebook or %matplotlib widget backend.

    Returns:
    - None
    """
    try:
        get_ipython().run_line_magic('matplotlib', 'widget')
    except:
        get_ipython().run_line_magic('matplotlib', 'notebook')

# Example usage in a Jupyter notebook:
#
# interactive_plot_setup()
#
# # Plot multiple Z profiles from the same or different DataSet instances
# plot_xy_profiles(data_set1, [0.2, 0.4], data_set2, [0.5, 0.7])
#
# # Plot multiple X profiles from the same or different DataSet instances
# plot_zy_profiles(data_set1, [0, 0.5], data_set2, [0.2, 0.4])
