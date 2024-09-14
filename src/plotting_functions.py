import matplotlib.pyplot as plt
import pandas as pd
import os
from IPython import get_ipython

from src.data_processing import DataSet


def plot_xy_profiles(*args):
    # TODO this function must plot XY profiles from the desired Z coordinate
    pass


def plot_zy_profiles(*args, tolerance_x_axis=0, save_path=None):
    # TODO this function must plot ZY profiles
    pass


def plot_2D_files(filepaths, filter_data=True, export_filtered=False):
    """
    Plots 2D data from one or more text files and allows optional filtering and export of filtered data.

    Parameters:
    ----------
    filepaths : list of str
        ['data1.txt', 'data2.txt']
        Each file should have three columns: X, Y, and scalar.

    filter_data : bool, optional (default=True)
        If True, rows where both the 'X' and 'Y' columns are zero will be filtered out before plotting.

    export_filtered : bool, optional (default=False)
        If True and filtering is applied, the filtered DataFrame will be saved to a new file with the
        format `originalname_filtered.txt` for each input file.

    Returns:
    -------
    ax : matplotlib.axes.Axes
    """

    # Initialize plot
    plt.figure(figsize=(8, 5))

    # Loop over each file in the filepaths
    for idx, filepath in enumerate(filepaths):
        # Read the text file into a pandas DataFrame
        df = pd.read_csv(filepath, sep='\s+', header=None, names=['X', 'Y', 'scalar'])

        if filter_data:
            # Filter out rows where both 'X' and 'Y' are zero
            df_filtered = -1*df[~((df['X'] == 0) & (df['Y'] == 0))]
        else:
            df_filtered = df  # No filtering

        # Plot the first two columns (X and Y)
        plt.plot(df_filtered['X'], df_filtered['Y'],
                 label=f'{os.path.basename(filepath)}')

        # Export the filtered data to a new file if needed
        if filter_data and export_filtered:
            filtered_filename = filepath.replace('.txt', '_filtered.txt')
            df_filtered.to_csv(filtered_filename, sep=' ', index=False, header=False)
            print(f"Filtered file saved as: {filtered_filename}")

    # Customize the plot
    plt.title('2D Plot of X vs Y')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)
    plt.legend(loc='best')  # Add a legend to distinguish between files
    ax = plt.gca()  # Get the current axis

    return ax  # Return the axis object

