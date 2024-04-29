import pandas as pd


class FileOperations:
    @staticmethod
    def text_downsampling(input_file_path="data.txt", output_file_path=None, factor=10, z_column_idx=1):
        """
        Filters lines from input file based on z coordinate spacing and writes to output file.

        Args:
        - input_file_path (str): Input file name. If path is not provided, it will read the root path.
        - output_file_path (str): Output file name. If path is not provided, it will write in the same input path.
        - factor (int): Coordinates between every "n" Z coordinate will be deleted
        - z_column_idx: Which column of the input data file the z coordinate is
        """
        # Set default output file name if not provided

        if output_file_path is None:
            output_file_path = input_file_path.replace('.txt', f'_downsampled_factor{factor}.txt')

        # Read all lines from input file
        with open(input_file_path, 'r') as f_in:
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
        with open(input_file_path, 'r') as f_in, open(output_file_path, 'w') as f_out:
            for line in f_in:
                z_coordinate = float(line.split()[z_column_idx])
                if z_coordinate in retained_z_values:
                    f_out.write(line)

        print(f'The new data set contains {len(retained_z_values)} profiles. File written: "{output_file_path}"')

    @staticmethod
    def txt_to_dict(filename):
        """
        Reads point data from a .txt file and organizes it into a dictionary.

        Args:
        - filename (str): Name of the file containing point data.

        Returns:
        - dict: Dictionary containing organized point data.
        """
        # Read the file into a DataFrame with column names
        df = pd.read_csv(filename, delim_whitespace=True, header=None, names=['x', 'z', 'y'])

        # Initialize an empty dictionary to store data
        data = {}

        # Iterate over unique 'z' values
        for z_value in df['z'].unique():
            # Filter the DataFrame for the current 'z' value
            z_df = df[df['z'] == z_value]

            # Extract 'x' and 'y' values for the current 'z' value and convert to lists
            x_values = z_df['x'].tolist()
            y_values = z_df['y'].tolist()

            # Store the 'x' and 'y' values as arrays in a dictionary
            data[z_value] = {'x': x_values, 'y': y_values}

        # Return the dictionary containing data for each 'z' coordinate
        return data
