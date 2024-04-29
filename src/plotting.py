import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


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
