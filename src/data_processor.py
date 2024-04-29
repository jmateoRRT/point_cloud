import pandas as pd


class DataProcessor:
    """
    This class contains all the operations needed to prepare the data that will be plotted
    """

    @staticmethod
    def txt_to_dict(filename):
        """
        Reads point data from a .txt file and organizes it into a dictionary. Z values will be the keys. It supposes
        that the columns are ['x', 'z', 'y']

        Args:
        - filename (str): Name of the file containing point data.

        Returns:
        - dict: Dictionary containing organized point data.
        """
        # Read the file into a DataFrame with column names
        df = pd.read_csv(filename, delim_whitespace=True, header=None, names=['x', 'z', 'y'])
        # Initialize an empty dictionary to store data
        dict_data = {}

        # Iterate over unique 'z' values
        for z_value in df['z'].unique():
            # Filter the DataFrame for the current 'z' value
            z_df = df[df['z'] == z_value]

            # Extract 'x' and 'y' values for the current 'z' value and convert to lists
            x_values = z_df['x'].tolist()
            y_values = z_df['y'].tolist()

            # Store the 'x' and 'y' values as arrays in a dictionary
            dict_data[z_value] = {'x': x_values, 'y': y_values}

        # Return the dictionary  containing data for each 'z' coordinate
        return dict_data

    @staticmethod
    def get_indices(dict_data):
        print(f"We are working with a data set containing {len(dict_data)} profiles.")
        user_input = input("Type the indices of the profiles you want to select, separated by comma")
        user_input = user_input.split(",")
        indices = [int(value.strip()) for value in user_input]
        return indices
