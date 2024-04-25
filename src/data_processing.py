import pandas as pd


def read_points(filename):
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
