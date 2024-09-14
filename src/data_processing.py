import pandas as pd
import os
import time
from src import logger
import settings
from src.helper_functions import find_closest_value
import matplotlib.pyplot as plt


class DataSet:
    """
    A class to handle operations for analyzing point cloud data.

    This class provides functionality to read a dataset from a file, generate profile information
    based on x and z coordinates, and find the closest coordinate values for analysis.
    """

    def __init__(self, filename: str = "data.txt", dirname: str = "", column_names: list = ['x', 'z', 'y', 'scalar']):
        """
        Initialize the DataSet instance and load the data.
        This constructor attempts to load data from the specified file within the given directory.

        Args:
        - filename (str): Name of the file to be read.
        - dirname (str): Directory name where the file is located.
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

        self.profiles_info = self._generate_profiles_info() # Generate profile information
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
        logger.info(f'Reading data from "{self.full_path}"...')
        df = pd.read_csv(self.full_path, sep=r'\s+', header=None, names=column_names)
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
        Find the closest z-coordinate value in the dataset that is less than or equal to the given z_coord.

        Args:
        - z_coord (float): The z-coordinate to find the closest match for.

        Returns:
        - float: The closest z-coordinate value found in the dataset.
        """
        return find_closest_value(self.df, z_coord, 'z')

    def _get_closest_x_value(self, x_coord: float) -> float:
        """
        Find the closest x-coordinate value in the dataset that is less than or equal to the given x_coord.

        Args:
        - x_coord (float): The x-coordinate to find the closest match for.

        Returns:
        - float: The closest x-coordinate value found in the dataset.
        """
        return find_closest_value(self.df, x_coord, 'x')

    def extract_XY_profile(self):
        # TODO extract and plot
        pass

    def extract_ZY_profile(self):
        # TODO extract and plot. Must iterate because X values are not constant
        pass
