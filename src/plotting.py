import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class DataProcessor:
    """
    This class contains all the operations needed to prepare the data that will be plotted
    """

    @staticmethod
    def txt_to_dict(filename):
        """
        Reads point data from a .txt file and organizes it into a dictionary. Z values will be the keys. It supposes
        that the columns are ['x', 'z', 'y']

        Args:
        - filename (str): Name of the file containing point data.

        Returns:
        - dict: Dictionary containing organized point data.
        """
        # Read the file into a DataFrame with column names
        df = pd.read_csv(filename, delim_whitespace=True, header=None, names=['x', 'z', 'y'])
        # Initialize an empty dictionary to store data
        data = {}

        # Iterate over unique 'z' values
        for z_value in df['z'].unique():
            # Filter the DataFrame for the current 'z' value
            z_df = df[df['z'] == z_value]

            # Extract 'x' and 'y' values for the current 'z' value and convert to lists
            x_values = z_df['x'].tolist()
            y_values = z_df['y'].tolist()

            # Store the 'x' and 'y' values as arrays in a dictionary
            data[z_value] = {'x': x_values, 'y': y_values}

        # Return the dictionary containing data for each 'z' coordinate
        return data

    @staticmethod
    def get_indices(data):
        print(f"We are working with a data set containing {len(data)} profiles.")
        user_input = input("Type the indices of the profiles you want to select, separated by comma")
        user_input = user_input.split(",")
        indices = [int(value.strip()) for value in user_input]
        return indices


class Plotter:

    @staticmethod
    def plot_3d(data, indices):
        """
        Plots 3D profiles for specific z value indices.

        Args:
        - data (dict): Dictionary containing organized point data. Obtained by using text_to_dict.
        - indices (list): List of indices corresponding to z values to plot.
        """
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111, projection='3d')

        for index in indices:
            # Extract 'x' and 'y' values from the dictionary for the current index
            z_value = list(data.keys())[index]
            x_profile = data[z_value]['x']
            y_profile = data[z_value]['y']
            ax.plot(x_profile, y_profile, zs=z_value, label=f'z = {z_value}')

        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
        ax.set_title('3D Profiles for Selected z Values')
        ax.legend()
        plt.show()

    @staticmethod
    def plot_2d(data, indices):
        """
        Plots 2D profiles for specific z value indices.

        Args:
        - data (dict): Dictionary containing organized point data.
        - indices (list): List of indices corresponding to z values to plot.
        """
        plt.figure(figsize=(10, 6))
        for index in indices:
            z_value = list(data.keys())[index]
            x_profile = data[z_value]['x']
            y_profile = data[z_value]['y']
            plt.plot(x_profile, y_profile, label=f'z = {z_value}')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Profiles for Selected z Values')
        plt.legend()
        plt.grid(True)
        plt.show()
