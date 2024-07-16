import pandas as pd
import os
import time
import settings
from src import logger


class DataSet:
    """
    This class contains operations needed to prepare the data that will be plotted.
    """

    def __init__(self, dirname: str = settings.dirname, filename: str = settings.filename,
                 column_names: list = settings.column_names):
        """
        Initialize the DataSet class. If no arguments are given, it will take the data from settings.py.

        Args:
        - dirname (str): Directory name where the file is located.
        - filename (str): Name of the file to be read.
        - column_names (list): List of column names for the data.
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

        self.profiles_info = self._generate_profiles_info()

        self._dict_normal_to_x = None
        self._dict_normal_to_z = None

        print(self.__repr__())  # Display the information about the profiles in the df

        # self.file_filtering = self.FileFiltering(self.full_path, self.profiles_info)

    def _read_df(self, column_names: list) -> pd.DataFrame:
        logger.info(f'Reading data from "{self.full_path}"...')
        df = pd.read_csv(self.full_path, delim_whitespace=True, header=None, names=column_names)
        logger.info(f'Data was correctly read. The shape of the matrix is {df.shape[0]} rows x {df.shape[1]} columns')
        return df

    def _generate_profiles_info(self) -> dict:
        """
        Calculate and return information about the data frame.

        Returns:
        - dict: Dictionary containing information about x and z coordinates (number of profiles, range and increment)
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
        logger.info(f'Profiles info was correctly generated')

        return info

    def __repr__(self):
        return (f'"{self.filename}" contains\n'
                f"- {self.profiles_info['x'][0]} profiles in the x coordinate, ranging from {self.profiles_info['x'][1]}, increment {self.profiles_info['x'][2]}\n"
                f"- {self.profiles_info['z'][0]} profiles in the z coordinate, ranging from {self.profiles_info['z'][1]}, increment {self.profiles_info['z'][2]}")

    @property
    def dict_normal_to_z(self):
        """
        Lazy evaluation for creating dict_normal_to_z.
        Create a dictionary of profiles normal to the z axis.

        Returns:
        - dict: Dictionary containing organized point data by z coordinates.
        """
        if self._dict_normal_to_z is None:
            logger.info(
                f"Creating a dict containing each of the {self.profiles_info['z'][0]} profiles in the z axis... ("
                f"usually at a rate of 1.000 profiles/s")

            start_time = time.time()  # Record the start time

            self._dict_normal_to_z = {
                z: {'x': self.df[self.df['z'] == z]['x'].tolist(), 'y': self.df[self.df['z'] == z]['y'].tolist()}
                for z in self.df['z'].unique()}
            elapsed_time = time.time() - start_time  # Calculate the elapsed time

            logger.info(f"Dict of profiles in z axis has been successfully created in {elapsed_time:.2f} seconds")
        return self._dict_normal_to_z

    @property
    def dict_normal_to_x(self):
        """
        Lazy evaluation for creating dict_normal_to_x.
        Create a dictionary of profiles normal to the x axis.

        Returns:
        - dict: Dictionary containing organized point data by x coordinates.
        """
        if self._dict_normal_to_x is None:
            logger.info(
                f"Creating a dict containing each of the {self.profiles_info['x'][0]} profiles in the x axis... ("
                f"usually at a rate of 1.000 profiles/s")
            start_time = time.time()  # Record the start time

            self._dict_normal_to_x = {
                x: {'z': self.df[self.df['x'] == x]['z'].tolist(), 'y': self.df[self.df['x'] == x]['y'].tolist()}
                for x in self.df['x'].unique()}

            elapsed_time = time.time() - start_time  # Calculate the elapsed time
            logger.info(f"Dict of profiles in x axis has been successfully created in {elapsed_time:.2f} seconds")
        return self._dict_normal_to_x


class FileFiltering:
    """
    This class provides methods to filter a .txt file and output a filtered file.
    """

    @staticmethod
    def downsize_by_intervals(data_set: DataSet, axle: str = "z", interval: float = 1):
        """
        Filter the DataFrame from the DataSet and return a new instance of the DataSet class, with the operation performed.
        The operation is to reduce the number of profiles in the selected axle, by keeping only the profile corresponding to
        the desired interval or increment in mm. If the given increment does not match a profile coordinate, then use the closest
        coordinate in descending order. Also, output a new .txt file in the source directory, renamed to *_intervals_of_x.txt.

        Args:
        - data_set (DataSet): The DataSet instance to filter.
        - axle (str): The axle to filter by ("x" or "z").
        - interval (float): The interval or increment in mm.

        Returns:
        - DataSet: A new DataSet instance with the filtered data.
        """

        if axle not in ['x', 'z']:
            raise ValueError("Axle must be 'x' or 'z'.")

        # Get unique values in the specified axle and sort them in descending order
        unique_values = sorted(data_set.df[axle].unique(), reverse=True)

        # Select values at the specified interval
        selected_values = [unique_values[0]]
        for value in unique_values:
            if selected_values[-1] - value >= interval:
                selected_values.append(value)

        # Filter the DataFrame to keep only the selected profiles
        filtered_df = data_set.df[data_set.df[axle].isin(selected_values)]

        # Output the filtered data to a new .txt file
        output_filename = f"{data_set.filename.replace('.txt', '')}_intervals_of_{axle}.txt"
        output_path = os.path.join(os.path.dirname(data_set.full_path), output_filename)
        filtered_df.to_csv(output_path, sep=' ', index=False, header=False)
        logger.info(f"Filtered data written to {output_path}")

        # Create and return a new DataSet instance with the filtered data
        new_data_set = DataSet(dirname=os.path.dirname(data_set.full_path), filename=output_filename,
                               column_names=data_set.df.columns.tolist())
        return new_data_set
    @staticmethod
    def downsize_by_downsampling(data_set: DataSet, factor: int = 10, z_column_idx: int = 1):
        """
        """
        # TODO write code
        pass

    @staticmethod
    def downsize_by_average_profiles(data_set: DataSet, interval: float):
        # TODO write code
        pass

    @staticmethod
    def downsize_by_trimming():
        # TODO write code
        pass

    def get_mean_profile(self, indices: list = None):
        # TODO. This function must return a .csv file containing a profile from certain z coordinates
        pass

