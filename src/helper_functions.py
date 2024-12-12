from typing import List, Any

import numpy
import pandas
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from scipy.interpolate import griddata
from scipy.optimize import curve_fit
from IPython.display import display
from src.helper_plotting import plot_xy_profiles, plot_profiles_with_horizontal_line, plot_fit_results

from src import logger


def find_closest_value(df: pd.DataFrame, value: float, axis: str):
    """
    Find the closest value in the specified axis (x or z) in descending order.

    Args:
    - df (pd.DataFrame): The DataFrame containing the data.
    - value (float): The value to search for.
    - axis (str): The axis to search ('x' or 'z').

    Returns:
    - float: The closest value found.
    """
    unique_values = sorted(df[axis].unique(), reverse=True)
    for val in unique_values:
        if val <= value:
            return val
    return unique_values[-1]  # Return the smallest value if none are less than the given value


def gauss_function(x, a, mu, sigma):
    return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _select_z_list(df, z_values, samples, z_range) -> None | tuple[float]:
    """
    Returns a list of coordinates of the actual df based on the user selection

    Args:
        df ():
        z_values (): List of all unique z values in the df
        samples (): Number of samples (z values) that the user wants to select
        z_range (): Optional, to filter the min and max z values of the desired range

    """
    # Check if the selected data is available
    if df.empty:
        logger.info("No data available. Please ensure data is loaded.")
        return None

    # Apply z_range filter if provided
    if z_range is not None:
        z_min, z_max = z_range
        z_values = [z for z in z_values if z_min <= z <= z_max]

    # Select Z values based on samples input
    if samples == "all":
        selected_z_list = sorted(z_values)
    elif isinstance(samples, int) and samples > 0:
        selected_z_list = _get_z_intermediate_values(df, z_values, samples)
    else:
        logger.warning('Argument samples must be a positive integer or "all".')
        selected_z_list = None
    return selected_z_list


def _interpolate_df(df: pd.DataFrame, x_res, z_res) -> pd.DataFrame:
    """
    Interpolate the original dataset to ensure consistent resolution along X and Z axes.

    The interpolation is done on a grid where:
    - X values are interpolated at intervals of x_res.
    - Z values are interpolated at intervals of z_res.
    """
    if df.empty:
        logger.warning("Dataset is empty. Cannot interpolate.")
        return

    logger.info(f"Interpolating values to create a fixed matrix with the desired resolution x={x_res}, "
                f"z={z_res}")

    # Create the grid for interpolation
    x_min, x_max = df['x'].min(), df['x'].max()
    z_min, z_max = df['z'].min(), df['z'].max()

    # Generate the grid points for X and Z
    x_grid = np.round(np.arange(np.floor(x_min), np.ceil(x_max) + x_res, x_res), decimals=1)
    z_grid = np.round(np.arange(np.floor(z_min), np.ceil(z_max) + z_res, z_res), decimals=1)

    # Generate the meshgrid of X and Z for interpolation
    grid_x, grid_z = np.meshgrid(x_grid, z_grid)

    # Interpolate the data on this grid
    points = df[['x', 'z']].values  # Original points
    values = df[['y', 'scalar']].values  # Values to interpolate (y, scalar)

    # Apply griddata interpolation for each column (y and scalar)
    interpolated_y = griddata(points, values[:, 0], (grid_x, grid_z), method='linear', fill_value=np.nan)
    # interpolated_scalar = griddata(points, values[:, 1], (grid_x, grid_z), method='linear', fill_value=np.nan)

    # Flatten the grid and interpolated values, and create the filtered DataFrame
    df_filtered = pd.DataFrame({
        'x': grid_x.ravel(),
        'z': grid_z.ravel(),
        'y': interpolated_y.ravel(),  # optional, add: 'scalar': interpolated_scalar.ravel()
    }).dropna()  # Drop rows with NaN (no interpolated values).

    # Logging size after interpolation
    logger.info(f"Interpolation performed")

    return df_filtered


def subtract_df(df_pre, df):
    """
    Subtracts the 'y' coordinates of two point clouds, matching on 'x' and 'z'.

    The result is stored in df_subtracted, which contains:
    - 'x': x-coordinate.
    - 'z': z-coordinate.
    - 'y_difference': The difference between 'y' values of matching rows.

    Raises:
    ValueError: If there are no matching keys between the two DataFrames.
    """
    try:
        # Merge the two DataFrames on 'x' and 'z'
        merged_df = pd.merge(
            df,
            df_pre,
            on=['x', 'z'],
            suffixes=('_interp', '_pre')
        )

        # Compute the difference of 'y' coordinates
        merged_df['y'] = merged_df['y_interp'] - merged_df['y_pre']

        # Retain only the relevant columns
        df_subtracted = merged_df[['x', 'z', 'y']]
        return df_subtracted

    except KeyError as e:
        raise ValueError(f"Key error during merge: {e}")
    except Exception as e:
        raise RuntimeError(f"An unexpected error occurred: {e}")


def _displace_profiles(profiles: dict, axis: str, value: float):
    """
    Helper function to displace profiles along a given axis (either 'x' or 'y') by a certain value.

    Parameters:
    - profiles: Dictionary of profiles (name -> DataFrame).
    - axis: 'x' or 'y', axis along which to displace.
    - value: Amount to displace the profiles by.
    - selected_names: List of profiles to displace. If None, all profiles will be displaced.
    """

    for profile in profiles:
        if profile in profiles:
            df = profiles[profile]
            if axis in df.columns:
                df[axis] += value
                profiles[profile] = df
                logger.info(f"Profile {profile} displaced along {axis}-axis by {value}.")
            else:
                logger.warning(f"Invalid axis: {axis}. Column not found in profile {profile}.")
        else:
            logger.warning(f"Profile {profile} not found.")


def _apply_rotation(df, angle_deg):
    """
    Helper method to rotate a profile by a given angle.

    Parameters:
    - df: The profile data (DataFrame) containing 'x' and 'y' columns.
    - angle_deg: The angle in degrees for rotation.

    Returns:
    - DataFrame with the rotated 'x' and 'y' values.
    """
    # Convert angle to radians
    angle_rad = np.deg2rad(angle_deg)

    # Create the rotation matrix
    rotation_matrix = np.array([[np.cos(angle_rad), -np.sin(angle_rad)],
                                [np.sin(angle_rad), np.cos(angle_rad)]])

    # Apply the rotation to the 'x' and 'y' columns
    rotated_coords = np.dot(df[['x', 'y']], rotation_matrix)

    # Create a new DataFrame with the rotated coordinates
    df_rotated = df.copy()
    df_rotated['x'] = rotated_coords[:, 0]
    df_rotated['y'] = rotated_coords[:, 1]

    return df_rotated


def show_methods(self):
    """
    Dynamically retrieves and displays available methods with their docstrings (descriptions).
    """
    print("\nAvailable Methods and Descriptions:")
    for method_name in dir(self):
        # Skip private methods and attributes (those starting with '_')
        if not method_name.startswith('_'):
            method = getattr(self, method_name)
            if callable(method):
                docstring = method.__doc__.strip() if method.__doc__ else "No description available."
                print(f"- {method_name}(): {docstring}")


def linear_function(x, m, c):
    return m * x + c


def fit_profiles_to_curve(profiles: dict, open_html: bool = False, title=None, fix_axis: bool = False, p0: list = None,
                          maxfev=2000, bounds=(-np.inf, np.inf), XYmode: bool = False):
    """
    Performs Gaussian curve fitting for the given profiles and updates the profiles with fitted curves.

    Parameters:
    - profiles: Dictionary containing profiles with 'x' and 'y' data.
    - p0: Initial guesses for the parameters (optional).
    - maxfev: Maximum number of function evaluations during the fit.
    - bounds: Bounds for the parameters (optional).

    Returns:
    - fit_results_df: DataFrame containing the fitting parameters for each profile and summary statistics.
    """
    fit_results = []

    for name, df in profiles.items():
        # Make sure df is a copy, not a slice
        df = df.copy()
        x_data, y_data = df['x'], df['y']

        # Set initial guess for Gaussian fitting if not provided
        if p0 is None:
            p0 = [y_data.min(), x_data.mean(), np.std(x_data)]  # Default guesses: [amplitude, mu, sigma]

        fit_func = gauss_function

        try:
            # Perform curve fitting for Gaussian
            popt, _ = curve_fit(fit_func, x_data, y_data, p0=p0, maxfev=maxfev, bounds=bounds)
            a, mu, sigma = popt

            # Append the Gaussian fitting parameters (taking the absolute value of sigma)
            fit_results.append((name, a, abs(sigma), mu))

            # Compute the fitted curve and update the profile's DataFrame
            df.loc[:, 'y_fitted'] = fit_func(x_data, *popt)  # Use .loc to avoid SettingWithCopyWarning
            profiles[name] = df

        except RuntimeError as e:
            print(f"Curve fitting failed for {name}: {e}")
            continue

    # Create DataFrame with the fit results
    fit_results_df = pd.DataFrame(fit_results,
                                  columns=['Profile_name', 'Amplitude (a)', 'Std Dev (σ)', 'Mean (mu)'])

    # Calculate the area under the Gaussian curve for each profile
    fit_results_df['Area (mm²)'] = fit_results_df.apply(
        lambda row: row['Amplitude (a)'] * row['Std Dev (σ)'] * np.sqrt(2 * np.pi), axis=1)

    if not XYmode:
        # Compute min and max z-values based on profile names and the count of profiles
        z_values = fit_results_df['Profile_name'].astype(float)
        min_z, max_z = z_values.min(), z_values.max()
        profile_count = len(fit_results_df)

        # Prepare stats summary including number of profiles and z range
        param_stats = {
            'Parameter': ['Profile count and Z-range', 'Amplitude (a)', 'Std Dev (σ)', 'Mean (mu)', 'Area (mm²)'],
            'Mean': [f"{profile_count} profiles",
                     fit_results_df['Amplitude (a)'].mean(),
                     fit_results_df['Std Dev (σ)'].mean(),
                     fit_results_df['Mean (mu)'].mean(),
                     fit_results_df['Area (mm²)'].mean()],
            'Standard Deviation': [f"Z range: ({min_z}, {max_z})",
                                   fit_results_df['Amplitude (a)'].std(),
                                   fit_results_df['Std Dev (σ)'].std(),
                                   fit_results_df['Mean (mu)'].std(),
                                   fit_results_df['Area (mm²)'].std()]
        }

        fit_overview = pd.DataFrame(param_stats)
    else:
        fit_overview = None

    plot_fit_results(fit_results_df, fit_overview, open_html, title, fix_axis)

    return profiles, fit_results_df, fit_overview


def generate_profiles(df, column='z'):
    profiles = {}
    if column == 'z':
        for z_value in df['z'].unique():
            df_profile = df[df['z'] == z_value][['x', 'y']]
            profiles[z_value] = df_profile

    if column == 'x':
        for x_value in df['x'].unique():
            df_profile = df[df['x'] == x_value][['z', 'y']]
            profiles[x_value] = df_profile

    return profiles


def rotate_dataframe(df, angle: float):
    """
    Rotate all profiles in the XY plane by a specified angle (in radians).

    Parameters:
    - angle (float): The rotation angle in radians.

    Returns:
    - self: The instance with rotated profiles.
    """
    cos_theta = np.cos(angle)
    sin_theta = np.sin(angle)

    x_new = df['x'] * cos_theta - df['y'] * sin_theta
    y_new = df['x'] * sin_theta + df['y'] * cos_theta

    df['x'], df['y'] = x_new, y_new
    logger.info(f"Profiles have been rotated by {np.degrees(angle)} degrees.")
    return df


def align_profiles(df, x_target, x_range=None):
    """
    Aligns 2D profiles in the XY plane by shifting the y-values such that the average y-value
    of points in the x-coordinate range [x_target - x_range, x_target + x_range] is 0 for each profile.

    Parameters:
        df (pd.DataFrame): DataFrame containing columns ['x', 'y', 'z'] representing the point cloud.
        x_target (float): The x-coordinate where the y-value should be aligned to 0.
        x_range (float, optional): The range around x_target to consider for averaging y-values.
            If None, only the closest x-coordinate to x_target is used.

    Returns:
        pd.DataFrame: The updated DataFrame with aligned y-values.
    """
    aligned_df = df.copy()

    # Find unique z values representing different profiles
    unique_z = aligned_df['z'].unique()

    for z_val in unique_z:
        # Extract the profile for the current z value
        profile = aligned_df[aligned_df['z'] == z_val]

        # Check if the profile is empty
        if profile.empty:
            print(f"Warning: Profile for z={z_val} is empty. Skipping.")
            continue

        if x_range is not None:
            # Filter points within the range [x_target - x_range, x_target + x_range]
            x_min, x_max = x_target - x_range, x_target + x_range
            range_points = profile[(profile['x'] >= x_min) & (profile['x'] <= x_max)]

            if range_points.empty:
                print(f"Warning: No points found in range [{x_min}, {x_max}] for z={z_val}. Skipping.")
                continue

            # Compute the average y-value within the range
            y_offset = range_points['y'].mean()
        else:
            # Find the index of the closest x to x_target
            idx = (profile['x'] - x_target).abs().idxmin()

            # Retrieve the y-value at the closest point
            y_offset = profile.loc[idx, 'y']

        # Apply the offset to the entire profile
        aligned_df.loc[aligned_df['z'] == z_val, 'y'] -= y_offset

    return aligned_df


def filter_dataframe(df, xlim=None, ylim=None, zlim=None, minus = False):
    if df.empty:
        logger.info("Empty data frame, will not perform filtering")
        return df
    filtered_df = df

    if xlim:
        filtered_df = filtered_df[(filtered_df['x'] >= xlim[0]) & (filtered_df['x'] <= xlim[1])]

    if ylim:
        filtered_df = filtered_df[(filtered_df['y'] >= ylim[0]) & (filtered_df['y'] <= ylim[1])]

    if zlim:
        filtered_df = filtered_df[(filtered_df['z'] >= zlim[0]) & (filtered_df['z'] <= zlim[1])]

    if minus:
        filtered_df['y'] = -filtered_df['y']

    logger.info("Data frame filtered by user")
    return filtered_df


def get_profiles_and_title(source, profiles_mapping, z_list, z_values, title, title_suffix):
    """Helper function to determine profiles to plot and generate the title."""
    profiles_to_plot = {z: profiles_mapping[source][z] for z in z_list if z in profiles_mapping[source]}
    if profiles_to_plot:
        z_min, z_max = z_values.min(), z_values.max()
        generated_title = f"{title} | {title_suffix} | Z Range [{z_min}, {z_max}]"
        return profiles_to_plot, generated_title
    return None, None


def find_closest(array: np.ndarray, value: float) -> float:
    """
    Find the closest value in an array to the given value.

    Parameters:
    - array (np.ndarray): A 1D NumPy array of numerical values (e.g., X or Z coordinates).
    - value (float): The numerical value for which we want to find the closest match in the array.

    Returns:
    - float: The closest numerical value in the array to the given value.

    Notes:
    - The method assumes that the input array contains numerical values and is non-empty.
    - The input 'value' should be a scalar numeric type (int or float).
    - If the array contains non-numeric values, or if it is empty, the method will raise an error.
    """
    idx = (np.abs(array - value)).argmin()
    return array[idx]


def _get_z_intermediate_values(df, z_values, samples: int) -> tuple[float]:
    """
    Get intermediate Z values by interpolating between the min and max Z coordinates.

    Parameters:
    - samples_number (int): Number of interpolated Z values to generate.

    Returns:
    - list: List of interpolated Z values.
    """
    min_z, max_z = min(z_values), max(z_values)
    interpolated_values = np.linspace(min_z, max_z, samples)
    z_coord_list = (find_closest(z_values, z) for z in interpolated_values)
    return tuple(z_coord_list)


def displace_df(df, offset, axis):
    if df.empty:
        logger.warning(f'Data not found, df is empty')
        return df
    else:
        df[axis] += offset
        return df


def _calculate_z_limits(df):
    """
    Calculate and store information about the XY profiles along the Z axis.
    """
    if df.empty:
        return "Dataset is empty."

    z_values = np.sort(df['z'].unique())
    info = (f"There are {z_values.size} XY profiles along the Z coordinate. "
            f"The Z range is [{z_values.min()}, {z_values.max()}].")
    print(info)
    return z_values


def _read_from_txt(filepath: str, column_names: list) -> pd.DataFrame:
    """
    Read the dataset from a file and load it into a pandas DataFrame.

    Parameters:
    - filepath (str): Path to the dataset file.
    - column_names (list): List of column names for the dataset.

    Returns:
    - pd.DataFrame: DataFrame containing the dataset.
    """
    logger.info(f'Reading data from "{filepath}"...')
    df = pd.read_csv(filepath, sep=r'\s+', header=None, names=column_names)

    if len(column_names) != df.shape[1]:
        logger.warning(f"Expected {len(column_names)} columns but found {df.shape[1]}.")

    return df
