import pandas as pd
import os
import time
from src import logger
from src.helper_functions import find_closest_value
import matplotlib.pyplot as plt


class DataSet:
    """
    A class to handle operations for analyzing point cloud 3D data.

    This class provides functionality to read a dataset from a file, generate profile information
    based on x and z coordinates, and find the closest coordinate values for analysis.
    """

    def __init__(self, filepath: str = "data.txt", column_names: list = ['x', 'z', 'y', 'scalar']):
        """
        Initialize the DataSet instance and load the data.
        This constructor attempts to load data from the specified file within the given directory.

        """

        logger.info("Initializing DataSet class...")
        self.filepath = filepath
        self.filename = os.path.basename(filepath)

        try:
            self.df = self._read_df(column_names)
        except FileNotFoundError as e:
            logger.error(f"File not found: {e}")
            raise
        except Exception as e:
            logger.error(f"Error reading the file: {e}")
            raise

        self.profiles_info = self._generate_profiles_info()  # Generate profile information
        print(self.__repr__())  # Print a summary of the dataset for quick inspection

    def __repr__(self):
        """
        Provide a string representation of the DataSet instance, summarizing profile information.
        """
        return (f'"{self.filename}" contains '
                f"{self.profiles_info[0]} XY profiles along the Z coordinate. The range is {self.profiles_info[1]}")

    def _read_df(self, column_names: list) -> pd.DataFrame:
        """
        Read the dataset from the file and load it into a pandas DataFrame.
        """
        logger.info(f'Reading data from "{self.filename}"...')
        df = pd.read_csv(self.filename, sep=r'\s+', header=None, names=column_names)
        logger.info(f'Data was correctly read. The shape of the matrix is {df.shape[0]} rows x {df.shape[1]} columns')
        return df

    def _generate_profiles_info(self):
        """
        Calculate and return information about the XY profiles along Z
        """

        unique_values_z_axis = self.df['z'].nunique()
        min_z, max_z = self.df['z'].min(), self.df['z'].max()
        range_z = (min_z, max_z)

        info = [unique_values_z_axis, range_z]
        return info

    def _get_closest_z_value(self, z_coord: float) -> float:

        """
        Find the closest value in descending order.
        Returns:
        - float: The closest value found.
        """
        unique_values = sorted(self.df["z"].unique(), reverse=True)
        for val in unique_values:
            if val <= z_coord:
                return val

    def extract_XY_profiles(self, z_coords, save_txt=False):
        """
        Extract XY profiles at specified Z coordinates, plot them, and optionally save to .txt files.

        Parameters:
            z_coords (list): List of Z coordinates for which to extract XY profiles.
            save_txt (bool): If True, save the XY profiles to .txt files.
        """

        plt.figure(figsize=(8, 6))  # Create a plot

        for z in z_coords:
            # First adapt the z coordinate, so it matches an existing one
            z = self._get_closest_z_value(z)
            # Filter the dataframe for the given Z coordinate
            df_filtered = self.df[self.df['z'] == z]

            if df_filtered.empty:
                print(f"No data found for Z={z}")
                continue

            # Extract X and Y
            x_values = df_filtered['x'].values
            y_values = df_filtered['y'].values

            # Plot the profile
            plt.plot(x_values, y_values, label=f"Z={z}")

            # Optionally save to .txt
            if save_txt:
                filename = f"{self.filename}_2D_profile_Zcoord={z}.txt"
                with open(filename, 'w') as f:
                    for x, y in zip(x_values, y_values):
                        f.write(f"{x}   {y}\n")
                print(f"Saved profile to {filename}")

        # Configure plot settings
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('XY Profiles at certain Z Coordinates')
        plt.legend()
        plt.grid(True)
        plt.show()
        ax = plt.gca()  # Get the current axis

        return ax  # Return the axis object

    def extract_XYZ_profiles(self, z_coords, save_txt=False):
        """
        Extract XYZ profiles at specified Z coordinates, plot them in 3D, and optionally save to .txt files.

        Parameters:
            z_coords (list): List of Z coordinates for which to extract XY profiles.
            save_txt (bool): If True, save the XYZ profiles to .txt files.
        """

        fig = plt.figure(figsize=(10, 8))  # Create a figure for 3D plotting
        ax = fig.add_subplot(111, projection='3d')  # Create a 3D subplot

        all_data = []  # To store all (X, Z, Y) values for saving to file

        for z in z_coords:
            # First adapt the z coordinate, so it matches an existing one
            z = self._get_closest_z_value(z)
            # Filter the dataframe for the given Z coordinate
            df_filtered = self.df[self.df['z'] == z]

            if df_filtered.empty:
                print(f"No data found for Z={z}")
                continue

            # Extract X, Y, Z values
            x_values = df_filtered['x'].values
            y_values = df_filtered['y'].values
            z_values = [z] * len(x_values)  # Use a constant Z value for all points

            # Append the data to the all_data list
            all_data.extend(zip(x_values, z_values, y_values))

            # Plot the profile in 3D
            ax.plot(x_values, y_values, z_values, label=f"Z={z}")

            # Optionally save to a single .txt file
            if save_txt:
                filename = f"{self.filename.rsplit('.txt', 1)[0]}_3D_selected_Z_coords.txt"
                with open(filename, 'w') as f:
                    for x, z, y in all_data:
                        # Write values with 4 decimal places
                        f.write(f"{x:.4f}   {z:.4f}   {y:.4f}\n")
            print(f"Saved all profiles to {filename}")

        # Configure plot settings
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('3D XYZ Profiles at certain Z Coordinates')
        ax.legend()
        ax.grid(True)

        plt.show()

        return ax  # Return the 3D axis object



    def extract_ZY_profile(self):
        # TODO extract and plot. Must iterate because X values are not constant
        pass
