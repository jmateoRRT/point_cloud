import pandas as pd


class DataProcessor:
    """
    This class contains operations needed to prepare the data that will be plotted.
    """

    def __init__(self, filename):
        self.filename = filename
        self.data = self._txt_to_dict()

    def _txt_to_dict(self):
        """
        Reads point data from a .txt file and organizes it into a dictionary.
        Assumes columns are ['x', 'z', 'y'].

        Returns:
        - dict: Dictionary containing organized point data.
        """
        df = pd.read_csv(self.filename, delim_whitespace=True, header=None, names=['x', 'z', 'y'])
        dict_data = {z: {'x': df[df['z'] == z]['x'].tolist(), 'y': df[df['z'] == z]['y'].tolist()} for z in
                     df['z'].unique()}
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
