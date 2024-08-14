# src/plotting.py
import matplotlib.pyplot as plt

from src.data_processing import DataSet


def plot_xy_profile(dataset: DataSet, z_coord: float, save_path=None):
    """
    Plot the XY profile at a specific Z coordinate.

    Args:
    - dataset (DataSet): An instance of the DataSet class or any other source with 'df' attribute.
    - z_coord (float): The Z coordinate to plot the profile at.
    - save_path (str, optional): Path to save the plot. If None, the plot is not saved.
    """
    z_coord = dataset.get_closest_z_value(z_coord)
    df_filtered = dataset.df[(dataset.df['z'] >= z_coord - 0.0005) & (dataset.df['z'] <= z_coord + 0.0005)]

    plt.figure(figsize=(10, 6))
    plt.plot(df_filtered['x'], df_filtered['y'])
    plt.title(f'XY Profile at Z={z_coord}')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)

    if save_path:
        plt.savefig(save_path)

    plt.show()


def plot_zy_profile(dataset, x_coord, save_path=None):
    """
    Plot the ZY profile at a specific X coordinate.

    Args:
    - dataset (DataSet): An instance of the DataSet class or any other source with 'df' attribute.
    - x_coord (float): The X coordinate to plot the profile at.
    - save_path (str, optional): Path to save the plot. If None, the plot is not saved.
    """
    x_coord = dataset.get_closest_x_value(x_coord)
    df_filtered = dataset.df[(dataset.df['x'] >= x_coord - 0.0005) & (dataset.df['x'] <= x_coord + 0.0005)]

    plt.figure(figsize=(10, 6))
    plt.plot(df_filtered['z'], df_filtered['y'])
    plt.title(f'ZY Profile at X={x_coord}')
    plt.xlabel('Z')
    plt.ylabel('Y')
    plt.grid(True)

    if save_path:
        plt.savefig(save_path)

    plt.show()
