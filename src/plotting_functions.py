import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np

from src.data_processing import DataSet


def plot_xy_profiles(*args):
    # TODO this function must plot XY profiles from the desired Z coordinate
    pass


def plot_zy_profiles(*args, tolerance_x_axis=0, save_path=None):
    # TODO this function must plot ZY profiles
    pass


def plot_2D_files(filepaths, filter_data=True, export_filtered=False, y_coord=None):
    """
    Plots 2D data from one or more text files, allows optional filtering, export of filtered data,
    and calculates area under a horizontal line defined by `y_coord`.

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

    y_coord : float, optional (default=None)
        If provided, a horizontal line will be drawn at this Y-coordinate, and the area between the
        line and the curve for each dataset will be calculated.

    Returns:
    -------
    ax : matplotlib.axes.Axes
        The axes object with the plot.

    areas : dict
        A dictionary containing the area under the curve for each file.
    """

    # Initialize plot
    plt.figure(figsize=(8, 5))
    areas = {}  # To store the area under the curve for each file

    # Loop over each file in the filepaths
    for idx, filepath in enumerate(filepaths):
        # Read the text file into a pandas DataFrame
        df = pd.read_csv(filepath, sep='\s+', header=None, names=['X', 'Y', 'scalar'])

        if filter_data:
            # Filter out rows where both 'X' and 'Y' are zero
            df_filtered = -df[~((df['X'] == 0) & (df['Y'] == 0))]
        else:
            df_filtered = df  # No filtering

        # Plot the first two columns (X and Y)
        plt.plot(df_filtered['X'], df_filtered['Y'], label=f'{os.path.basename(filepath)}')

        # Calculate area under the curve relative to the specified y_coord
        if y_coord is not None:
            # Only consider points where Y < y_coord (i.e., below the line)
            y_below = np.where(df_filtered['Y'] < y_coord, y_coord - df_filtered['Y'], 0)
            # Use the trapezoidal rule to calculate the area for the points under the line
            area = np.trapz(y_below, df_filtered['X'])
            areas[os.path.basename(filepath)] = area  # Store the area for this file

        # Export the filtered data to a new file if needed
        if filter_data and export_filtered:
            filtered_filename = filepath.replace('.txt', '_filtered.txt')
            df_filtered.to_csv(filtered_filename, sep=' ', index=False, header=False)
            print(f"Filtered file saved as: {filtered_filename}")

    # Plot the horizontal line if y_coord is provided
    if y_coord is not None:
        plt.axhline(y=y_coord, color='r', linestyle='--', label=f'Horizontal Line (y={y_coord})')

    # Customize the plot
    plt.title('2D Plot of X vs Y with Optional Horizontal Line')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)
    plt.legend(loc='best')  # Add a legend to distinguish between files
    ax = plt.gca()  # Get the current axis

    # Print areas in a table format
    if areas:
        print("\nAreas under the curve relative to y =", y_coord)
        areas_df = pd.DataFrame(list(areas.items()), columns=['File', 'Area'])
        print(areas_df.to_string(index=False))

    return ax, areas  # Return the axis object and areas
