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
            logger.info(f"Creating a dict containing each of the {self.profiles_info['x'][0]} profiles in the x axis... ("
                        f"usually at a rate of 1.000 profiles/s")
            start_time = time.time()  # Record the start time

            self._dict_normal_to_x = {x: {'z': self.df[self.df['x'] == x]['z'].tolist(), 'y': self.df[self.df['x'] == x]['y'].tolist()}
                         for x in self.df['x'].unique()}

            elapsed_time = time.time() - start_time  # Calculate the elapsed time
            logger.info(f"Dict of profiles in x axis has been successfully created in {elapsed_time:.2f} seconds")
        return self._dict_normal_to_x

    def write_df_to_txt(self):
        # TODO method to write current Data set to a txt file
        pass

    class FileFiltering:
        """
        This class provides methods to filter a .txt file and output a filtered file.
        """

        # TODO fix this class. Is it better inside DataSet or not?

        def __init__(self, full_path: str, info: dict):
            """
            Initialize the FileFiltering class.

            Args:
            - full_path (str): Full path of the file to be filtered.
            - info (dict): Information about the data.
            """
            self.full_path = full_path
            self.info = info
            logger.info(f"FileFiltering initialized")

        @staticmethod
        def z_axis_downsampling(output_file_name: str = None, factor: int = 10, z_column_idx: int = 1):
            """
            Downsample the data based on z coordinate spacing and write to output file.

            Args:
            - output_file_name (str, optional): Output file name. Defaults to a modified version of input file name.
            - factor (int): Coordinates between every "n" Z coordinate will be deleted.
            - z_column_idx (int): Column index of the z coordinate in the input data file.
            """

            output_file_name = self.full_path.replace('.txt', f'_downsampled_factor{factor}.txt')

            with open(self.full_path, 'r') as f_in:
                lines = f_in.readlines()

            z_values = [float(line.split()[z_column_idx]) for line in lines]
            z_values_unique = sorted(set(z_values))

            print(f"The original data set contains {len(z_values_unique)} profiles in the z direction.\n"
                  f"We will reduce it by a factor of {factor}...")

            retained_z_values = [value for idx, value in enumerate(z_values_unique) if idx % factor == 0]

            with open(self.full_path, 'r') as f_in, open(output_file_name, 'w') as f_out:
                for line in f_in:
                    z_coordinate = float(line.split()[z_column_idx])
                    if z_coordinate in retained_z_values:
                        f_out.write(line)

            print(f'The new data set contains {len(retained_z_values)} profiles. File written: "{output_file_name}"')

        def txt_trimming(self):
            # TODO write code
            pass

        def get_mean_profile(self, indices: list = None):
            # TODO. This function must return a .csv file containing a profile from certain z coordinates
            pass
