import pandas as pd
import os
import time
from src import logger
import settings
from src.helper_functions import find_closest_value
import matplotlib.pyplot as plt


class DataSet:
    """
    A class to handle operations for preparing and analyzing point cloud data.

    This class provides functionality to read a dataset from a file, generate profile information
    based on x and z coordinates, and find the closest coordinate values for analysis.
    """

    def __init__(self, dirname: str = settings.dirname, filename: str = settings.filename,
                 column_names: list = settings.column_names):
        """
        Initialize the DataSet instance and load the data.

        This constructor attempts to load data from the specified file within the given directory.
        If no arguments are provided, default values from settings.py are used.

        Args:
        - dirname (str): Directory name where the file is located.
        - filename (str): Name of the file to be read.
        - column_names (list): List of column names for the data.

        Raises:
        - FileNotFoundError: If the specified file does not exist.
        - Exception: If there is an error reading the file.
        """

        logger.info("Initializing DataSet class...")
        self.filename = filename
        self.full_path = os.path.join(dirname, filename)

        try:
            self.df = self._read_df(column_names)
        except FileNotFoundError as e:
            logger.error(f"File not found: {e}")
            raise
        except Exception as e:
            logger.error(f"Error reading the file: {e}")
            raise

        # Generate profile information about the x and z coordinates
        self.profiles_info = self._generate_profiles_info()

        # These dictionaries can be used for further calculations or analysis
        self._dict_normal_to_x = None
        self._dict_normal_to_z = None

        # Print a summary of the dataset for quick inspection
        print(self.__repr__())

    def __repr__(self):
        """
        Provide a string representation of the DataSet instance, summarizing profile information.

        Returns:
        - str: A summary of the dataset including the number of profiles and their ranges and increments.
        """
        return (f'"{self.filename}" contains\n'
                f"- {self.profiles_info['x'][0]} profiles in the x coordinate, ranging from {self.profiles_info['x'][1]}, increment {self.profiles_info['x'][2]}\n"
                f"- {self.profiles_info['z'][0]} profiles in the z coordinate, ranging from {self.profiles_info['z'][1]}, increment {self.profiles_info['z'][2]}")

    def _read_df(self, column_names: list) -> pd.DataFrame:
        """
        Read the dataset from the file and load it into a pandas DataFrame.

        Args:
        - column_names (list): List of column names to use for the DataFrame.

        Returns:
        - pd.DataFrame: A DataFrame containing the loaded data.

        Raises:
        - Exception: If there is an error during file reading.
        """
        logger.info(f'Reading data from "{self.full_path}"...')
        df = pd.read_csv(self.full_path, delim_whitespace=True, header=None, names=column_names)
        logger.info(f'Data was correctly read. The shape of the matrix is {df.shape[0]} rows x {df.shape[1]} columns')
        return df

    def _generate_profiles_info(self) -> dict:
        """
        Calculate and return information about the x and z coordinates in the dataset.

        This method computes the number of unique profiles along the x and z axes, their ranges,
        and the increment between consecutive profiles.

        Returns:
        - dict: A dictionary containing information about the x and z coordinates, including:
            - Number of profiles
            - Range of values (min, max)
            - Increment between consecutive profiles
        """
        num_profiles_x_axis = self.df['x'].nunique()
        min_x, max_x = self.df['x'].min(), self.df['x'].max()
        range_x = (min_x, max_x)
        unique_x_sorted = sorted(self.df['x'].unique())
        increment_x = unique_x_sorted[1] - unique_x_sorted[0] if num_profiles_x_axis > 1 else 0

        num_profiles_z_axis = self.df['z'].nunique()
        min_z, max_z = self.df['z'].min(), self.df['z'].max()
        range_z = (min_z, max_z)
        unique_z_sorted = sorted(self.df['z'].unique())
        increment_z = unique_z_sorted[1] - unique_z_sorted[0] if num_profiles_z_axis > 1 else 0

        info = {
            "x": [num_profiles_x_axis, range_x, increment_x],
            "z": [num_profiles_z_axis, range_z, increment_z]
        }
        logger.info('Profiles info was correctly generated')
        return info

    def get_closest_z_value(self, z_coord: float) -> float:
        """
        Find the closest z-coordinate value in the dataset that is less than or equal to the given z_coord.

        Args:
        - z_coord (float): The z-coordinate to find the closest match for.

        Returns:
        - float: The closest z-coordinate value found in the dataset.
        """
        return find_closest_value(self.df, z_coord, 'z')

    def get_closest_x_value(self, x_coord: float) -> float:
        """
        Find the closest x-coordinate value in the dataset that is less than or equal to the given x_coord.

        Args:
        - x_coord (float): The x-coordinate to find the closest match for.

        Returns:
        - float: The closest x-coordinate value found in the dataset.
        """
        return find_closest_value(self.df, x_coord, 'x')
