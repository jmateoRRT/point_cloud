import pandas as pd
import os, time
import settings
from src import logger

# TODO add feature for plotting (x,y) profiles from a certain z coordinate
# TODO add feature for plotting (z,y) profiles from a certain x coordinate

# TODO add feature for calculating mean profile using a certain range of profiles, along x axis and along z axis

# TODO add feature for plotting profiles from a certain calculated average

# TODO add feature for writing calculated averages into new txt files




class DataProcessor:
    """
    This class contains operations needed to prepare the data that will be plotted.
    """

    def __init__(self, dirname=settings.dirname, filename=settings.filename, column_names=settings.column_names):
        """
        Initialize the DataProcessor class. If no arguments are given, it will take the data from settings.py

        Args:
        - dirname (str): Directory name where the file is located.
        - filename (str): Name of the file to be read.
        - column_names (list): List of column names for the data.
        """
        logger.info("Initializing DataProcessor class...")
        self.dirname = dirname
        self.filename = filename
        self.full_path = os.path.join(dirname, filename)

        self.df = self.read_df(column_names)
        self.profiles_info = self.generate_profiles_info()

        print(self.__repr__())  # Display the information about the profiles in the df

        # Uncomment the following lines if needed
        # self.data_z_axis = self.create_dict_normal_to_z()
        # self.data_x_axis = self.create_dict_normal_to_x()

        self.file_filtering = self.FileFiltering(self.full_path, self.profiles_info)

    def read_df(self, column_names):
        logger.info(f'Reading data from "{self.full_path}"...')
        df = pd.read_csv(self.full_path, delim_whitespace=True, header=None, names=column_names)
        logger.info(f'Data was correctly read. The shape of the matrix is {df.shape[0]} rows x {df.shape[1]} columns')
        return df

    def generate_profiles_info(self):
        """
        Calculate and return information about the data frame.

        Returns:
        - dict: Dictionary containing information about x and z coordinates (number of profiles, range and increment)
        """
        # Number of profiles in the x coordinate
        num_profiles_x_axis = self.df['x'].nunique()

        # Range of x coordinates
        min_x, max_x = self.df['x'].min(), self.df['x'].max()
        range_x = (min_x, max_x)

        # Increment for x coordinates (assuming sorted and uniform increment)
        unique_x_sorted = sorted(self.df['x'].unique())
        increment_x = unique_x_sorted[1] - unique_x_sorted[0] if num_profiles_x_axis > 1 else 0

        # Number of profiles in the z coordinate
        num_profiles_z_axis = self.df['z'].nunique()

        # Range of z coordinates
        min_z, max_z = self.df['z'].min(), self.df['z'].max()
        range_z = (min_z, max_z)

        # Increment for z coordinates (assuming sorted and uniform increment)
        unique_z_sorted = sorted(self.df['z'].unique())
        increment_z = unique_z_sorted[1] - unique_z_sorted[0] if num_profiles_z_axis > 1 else 0

        # Return the information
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

    def create_dict_normal_to_z(self):
        """
        Create a dictionary of profiles normal to the z axis.

        Returns:
        - dict: Dictionary containing organized point data by z coordinates.
        """
        logger.info(f"Creating a dict containing each of the {self.profiles_info['z'][0]} profiles in the z axis...")

        start_time = time.time()  # Record the start time

        dict_data = {z: {'x': self.df[self.df['z'] == z]['x'].tolist(), 'y': self.df[self.df['z'] == z]['y'].tolist()}
                     for z in self.df['z'].unique()}
        elapsed_time = time.time() - start_time  # Calculate the elapsed time

        logger.info(f"Dict of profiles in z axis has been successfully created in {elapsed_time:.2f} seconds")

        return dict_data

    def create_dict_normal_to_x(self):
        """
        Create a dictionary of profiles normal to the x axis.

        Returns:
        - dict: Dictionary containing organized point data by x coordinates.
        """
        logger.info(f"Creating a dict containing each of the {self.profiles_info['x'][0]} profiles in the x axis...")

        start_time = time.time()  # Record the start time

        dict_data = {x: {'z': self.df[self.df['x'] == x]['z'].tolist(), 'y': self.df[self.df['x'] == x]['y'].tolist()}
                     for x in self.df['x'].unique()}

        elapsed_time = time.time() - start_time  # Calculate the elapsed time
        logger.info(f"Dict of profiles in x axis has been successfully created in {elapsed_time:.2f} seconds")

        return dict_data

    def get_indices(self):
        """
        Prompt user to input indices and return them as a list of integers.

        Returns:
        - list: List of indices input by the user.
        """
        print(f"We are working with a data set containing {len(self.profiles_info)} profiles.")
        user_input = input("Type the indices of the profiles you want to select, separated by commas: ")
        indices = [int(value.strip()) for value in user_input.split(",")]
        return indices

    class FileFiltering:
        """
        This class provides methods to filter a .txt file and output a filtered file.
        """

        def __init__(self, full_path, info):
            """
            Initialize the FileFiltering class.

            Args:
            - full_path (str): Full path of the file to be filtered.
            - info (dict): Information about the data.
            """
            self.full_path = full_path
            self.info = info
            logger.info(f"FileFiltering initialized")

        def z_axis_downsampling(self, output_file_name=None, factor=10, z_column_idx=1):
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

        def get_mean_profile(self, indices=None):
            # TODO. This function must return a .csv file containing a profile from certain z coordinates
            pass
