# src/plotter.py
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Tuple
import numpy as np
from data_processing import DataSet


class Plotter:
    """
    This class provides static methods for plotting 2D and 3D profiles using DataSet instances.
    """

    @staticmethod
    def get_closest_z_values(z_values: List[float], target_z: float) -> float:
        """
        Get the closest z value in descending order to the target z value.

        Args:
        - z_values (list): List of z values available in the data.
        - target_z (float): The target z value to find the closest match for.

        Returns:
        - float: The closest z value found.
        """
        z_values = sorted(z_values, reverse=True)
        z_array = np.array(z_values)
        closest_z = z_array[z_array <= target_z][0] if np.any(z_array <= target_z) else z_values[0]
        return closest_z

    @staticmethod
    def plot_2d(data_processors_zcoords: List[Tuple['DataSet', List[float]]]):
        """
        Plots 2D profiles for specific z coordinates from given DataSet instances.

        Args:
        - data_processors_zcoords (list of tuples): Each tuple contains a DataSet instance and a list of z coordinates.
        """
        plt.figure(figsize=(10, 6))
        for dp, z_coords in data_processors_zcoords:
            data_z_axis = dp.create_dict_normal_to_z()
            available_z_values = list(data_z_axis.keys())
            for z_coord in z_coords:
                closest_z = Plotter.get_closest_z_values(available_z_values, z_coord)
                x_profile = data_z_axis[closest_z]['x']
                y_profile = data_z_axis[closest_z]['y']
                plt.plot(x_profile, y_profile, label=f'{dp.filename} - z = {closest_z}')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Profiles for Selected z Coordinates')
        plt.legend()
        plt.grid(True)
        plt.show()

    @staticmethod
    def plot_3d(data_processors_zcoords: List[Tuple['DataSet', List[float]]]):
        """
        Plots 3D profiles for specific z coordinates from given DataSet instances.

        Args:
        - data_processors_zcoords (list of tuples): Each tuple contains a DataSet instance and a list of z coordinates.
        """
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111, projection='3d')

        for dp, z_coords in data_processors_zcoords:
            data_z_axis = dp.create_dict_normal_to_z()
            available_z_values = list(data_z_axis.keys())
            for z_coord in z_coords:
                closest_z = Plotter.get_closest_z_values(available_z_values, z_coord)
                x_profile = data_z_axis[closest_z]['x']
                y_profile = data_z_axis[closest_z]['y']
                ax.plot(x_profile, y_profile, zs=closest_z, label=f'{dp.filename} - z = {closest_z}')

        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
        ax.set_title('3D Profiles for Selected z Coordinates')
        ax.legend()
        plt.show()
