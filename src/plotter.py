import matplotlib.pyplot as plt
from typing import List, Union
import numpy as np

import settings
from data_processing import DataSet


class Plotter:
    """
    This class provides static methods for plotting 2D profiles using DataSet instances.
    """

    @staticmethod
    def plot_2d(data_sets: Union[DataSet, List[DataSet]], z_coords: Union[float, List[float]] = settings.z_coords):
        #TODO personalize for x or z coordinate
        """
        Plot 2D profiles for the specified z coordinates from one or more DataSet instances.

        Args:
            data_sets (DataSet or List[DataSet]): A single DataSet instance or a list of DataSet instances.
            z_coords (float or List[float]): A single z coordinate or a list of z coordinates to plot.
        """
        if isinstance(data_sets, DataSet):
            data_sets = [data_sets]

        if isinstance(z_coords, float) or isinstance(z_coords, int):
            z_coords = [z_coords]

        plt.figure(figsize=(10, 6))

        for data_set in data_sets:
            for z_coord in z_coords:
                closest_z = Plotter._get_closest_z_value(data_set, z_coord)
                x_profile = data_set.dict_normal_to_z[closest_z]['x']
                y_profile = data_set.dict_normal_to_z[closest_z]['y']
                plt.plot(x_profile, y_profile, label=f'{data_set.filename} - z = {closest_z}')

        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Profiles for Selected z Coordinates')
        plt.legend()
        plt.grid(True)
        plt.show()

    @staticmethod
    def _get_closest_z_value(data_set: DataSet, target_z: float) -> float:
        """
        Get the closest descending z value to the target z value.

        Args:
            data_set (DataSet): The DataSet instance containing the data.
            target_z (float): The target z value to find the closest match for.

        Returns:
            float: The closest z value found.
        """
        z_values = sorted(data_set.df['z'].unique(), reverse=True)
        z_array = np.array(z_values)
        closest_z = z_array[z_array <= target_z][0] if np.any(z_array <= target_z) else z_values[-1]
        return closest_z
