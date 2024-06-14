import pandas as pd
import os
import settings
from src import logger


class DataProcessor:#
    """
    This class contains operations needed to prepare the data that will be plotted.
    """

    def __init__(self, dirname=settings.dirname, filename=settings.filename, column_names=settings.column_names):
        """
        :param dirname: Directory name where the data file is located (full path)
        :param filename: Name of the data file

        self.data_z_axis contains a dict of all the profiles along the z-axis
        self.data_y_axis contains a dict of all the profiles along the y-axis
        """
        logger.info("Initializing DataProcessor class...")
        self.dirname = dirname
        self.filename = filename
        self.full_path = os.path.join(dirname, filename)
        self.df = pd.read_csv(self.full_path, delim_whitespace=True, header=None, names=column_names)
        self.info = self.info()
        logger.info(f"{self.filename} has been read\n"
                    f"The x coordinate contains:\n"
                    f"{self.info['x'][0]} profiles, ranging from {self.info['x'][1]}\n"
                    f"The z coordinate contains:\n"
                    f"{self.info['z'][0]} profiles, ranging from {self.info['z'][1]}")

        self.data_z_axis = self.create_dict_normal_to_z()

    def info(self):
        # Number of profiles in the x coordinate
        num_unique_x = self.df['x'].nunique()

        # Range of x coordinates
        min_x, max_x = self.df['x'].min(), self.df['x'].max()
        range_x = (min_x, max_x)

        # Increment for x coordinates (assuming sorted and uniform increment)
        unique_x_sorted = sorted(self.df['x'].unique())
        increment_x = unique_x_sorted[1] - unique_x_sorted[0] if num_unique_x > 1 else 0

        # Number of profiles in the z coordinate
        num_unique_z = self.df['z'].nunique()
        # Range of z coordinates
        min_z, max_z = self.df['z'].min(), self.df['z'].max()
        range_z = (min_z, max_z)
        # Increment for z coordinates (assuming sorted and uniform increment)
        unique_z_sorted = sorted(self.df['z'].unique())
        increment_z = unique_z_sorted[1] - unique_z_sorted[0] if num_unique_z > 1 else 0

        # Return the information
        info_str = {
            "Coordinate": ["N° of profiles in that coordinate","Values range of that coordinate", "Values increment"],
            "x": [num_unique_x, range_x, increment_x],
            "z": [num_unique_z, range_z, increment_z]
        }
        return info_str

    def create_dict_normal_to_z(self):
        """
        Reads point data from a .txt file and organizes it into a dictionary.
        Assumes columns are ['x', 'z', 'y'].

        Returns:
        - dict: Dictionary containing organized point data.
        """
        # TODO names default may be set in a separated settings.txt
        dict_data = {z: {'x': self.df[self.df['z'] == z]['x'].tolist(), 'y': self.df[self.df['z'] == z]['y'].tolist()}
                     for z in self.df['z'].unique()}
        return dict_data

    def get_indices(self):
        print(f"We are working with a data set containing {len(self.data)} profiles.")
        user_input = input("Type the indices of the profiles you want to select, separated by commas: ")
        indices = [int(value.strip()) for value in user_input.split(",")]
        return indices


class FileFiltering:
    """
    This class provides methods to filter a .txt file.
    """

    def __init__(self, filename):
        self.filename = filename

    def txt_downsampling(self, output_file_name=None, factor=10, z_column_idx=1):
        """
        Filters lines from input file based on z coordinate spacing and writes to output file.

        Args:
        - output_file_name (str): Output file name.
        - factor (int): Coordinates between every "n" Z coordinate will be deleted.
        - z_column_idx (int): Which column of the input data file the z coordinate is.
        """
        if output_file_name is None:
            output_file_name = self.filename.replace('.txt', f'_downsampled_factor{factor}.txt')

        with open(self.filename, 'r') as f_in:
            lines = f_in.readlines()

        z_values = [float(line.split()[z_column_idx]) for line in lines]
        z_values_unique = sorted(set(z_values))

        print(f"The original data set contains {len(z_values_unique)} profiles in the z direction.\n"
              f"We will reduce it by a factor of {factor}...")

        retained_z_values = [value for idx, value in enumerate(z_values_unique) if idx % factor == 0]

        with open(self.filename, 'r') as f_in, open(output_file_name, 'w') as f_out:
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
