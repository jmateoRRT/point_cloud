

class FileFiltering:
    """
    This class provides different methods to filter a .txt file
    """

    @staticmethod
    def txt_downsampling(filename="data.txt", output_file_name=None, factor=10, z_column_idx=1):
        """
        Filters lines from input file based on z coordinate spacing and writes to output file.

        Args:

        - filename (str): Input file path and name. If path is not provided, it will read the root path.

        - output_file_name (str): Output file name. The path will be the same as input path.

        - factor (int): Coordinates between every "n" Z coordinate will be deleted

        - z_column_idx: Which column of the input data file the z coordinate is
        """

        # Set default output file name if not provided

        if output_file_name is None:
            output_file_name = filename.replace('.txt', f'_downsampled_factor{factor}.txt')

        # Read all lines from input file
        with open(filename, 'r') as f_in:
            lines = f_in.readlines()

        # Extract the values of the z column (by default is the 2nd column)
        z_values = [float(line.split()[z_column_idx]) for line in lines]
        # Make it a set, so it is only unique values, then sort it
        z_values_unique = sorted(set(z_values))

        print(
            f"The original data set contains {len(z_values_unique)} profiles in the z direction.\n"
            f"We will reduce it by a factor of {factor}...")

        # Now we will calculate which z values we will retain based on the factor condition
        retained_z_values = list()

        # Identify unique z coordinates to retain
        for idx, value in enumerate(z_values_unique):
            if idx % factor == 0:
                retained_z_values.append(value)

        # retained_z_values = z_values[::factor]

        # Write lines with retained z coordinates to the output file
        with open(filename, 'r') as f_in, open(output_file_name, 'w') as f_out:
            for line in f_in:
                z_coordinate = float(line.split()[z_column_idx])
                if z_coordinate in retained_z_values:
                    f_out.write(line)

        print(f'The new data set contains {len(retained_z_values)} profiles. File written: "{output_file_name}"')

    @staticmethod
    def txt_trimming(filename="data.txt"):
        # TODO write code
        pass

    @staticmethod
    def get_mean_profile(filename="data.txt", indices=None):
        # TODO. This function must return a .csv file containing a profile from certain z coordinates
        if indices is None:
            indices = [1]
        pass


