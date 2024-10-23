import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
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


def _displace_helper(profiles: dict, axis: str, value: float):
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


def fit_profiles_to_curve(profiles: dict, plot: bool = False, p0: list = None, maxfev=2000, bounds=(-np.inf, np.inf),
                          fit_type='gaussian'):
    """
    Performs curve fitting (Gaussian or Linear) for the given profiles and updates the profiles with fitted curves.

    Parameters:
    - profiles: Dictionary containing profiles with 'x' and 'y' data.
    - p0: Initial guesses for the parameters (optional).
    - maxfev: Maximum number of function evaluations during the fit.
    - bounds: Bounds for the parameters (optional).
    - fit_type: Type of curve to fit ('gaussian' or 'linear').

    Returns:
    - fit_results_df: DataFrame containing the fitting parameters for each profile.
    """
    fit_results = []

    for name, df in profiles.items():
        # Make sure df is a copy, not a slice
        df = df.copy()
        x_data, y_data = df['x'], df['y']

        # Select initial guesses based on the fit type
        if fit_type == 'gaussian':
            if p0 is None:
                p0 = [y_data.min(), x_data.mean(), np.std(x_data)]  # Default guesses: [amplitude, mu, sigma]
            fit_func = gauss_function
        elif fit_type == 'linear':
            if p0 is None:
                p0 = [1, 0]  # Default guesses: [slope, intercept]
            fit_func = linear_function
            bounds = (-np.inf, np.inf)  # Unbounded for linear fitting

        try:
            # Perform curve fitting
            popt, _ = curve_fit(fit_func, x_data, y_data, p0=p0, maxfev=maxfev, bounds=bounds)

            if fit_type == 'gaussian':
                a, mu, sigma = popt
                # Append the Gaussian fitting parameters
                fit_results.append((name, a, mu, sigma))
            elif fit_type == 'linear':
                m, c = popt
                fit_results.append((name, m, c))

            # Compute the fitted curve and update the profile's DataFrame
            df.loc[:, 'y_fitted'] = fit_func(x_data, *popt)  # Use .loc to avoid SettingWithCopyWarning

            # Update the modified df back into the profiles dictionary
            profiles[name] = df

        except RuntimeError as e:
            print(f"Curve fitting failed for {name}: {e}")
            continue

    # Create DataFrame with the fit results
    fit_results_df = []
    if fit_type == 'gaussian':
        fit_results_df = pd.DataFrame(fit_results,
                                      columns=['Profile_name', 'Amplitude (a)', 'Mean (mu)', 'Std Dev (sigma)'])

        # Calculate the area under the Gaussian curve for each profile
        fit_results_df['Area (mm²)'] = fit_results_df.apply(
            lambda row: row['Amplitude (a)'] * row['Std Dev (sigma)'] * np.sqrt(2 * np.pi), axis=1)

    elif fit_type == 'linear':
        fit_results_df = pd.DataFrame(fit_results, columns=['Profile_name', 'Slope (m)', 'Intercept (c)'])

    if plot:
        # Plot profiles with fitted curves
        plot_xy_profiles(profiles, title=f"Fit to {fit_type} curve")

    # Plot results depending on fit type
    if fit_type == 'gaussian':
        plot_fit_results(fit_results_df, fit_type='gaussian')
    elif fit_type == 'linear':
        plot_fit_results(fit_results_df, fit_type='linear')

    return profiles, fit_results_df


def _find_closest(arr, value: float, direction: str = 'above') -> float:
    """
    Find the immediate value either above or below the given value in a sorted ndarray.

    Parameters:
    arr (np.ndarray): Sorted numpy array
    value (float): Desired value to find the immediate match for
    direction (str): 'above' to return the next value >= value, 'below' to return the value <= value

    Returns:
    float: Immediate value in the array based on the specified direction
    """
    # Get the index where the value would be inserted to maintain sorted order
    idx = np.searchsorted(arr, value, side='left')

    if direction == 'above':
        # If the value is greater than all elements, return the last element
        if idx == len(arr):
            return arr[-1]
        return arr[idx]  # Value at or just above the target

    elif direction == 'below':
        # If the value is smaller than all elements, return the first element
        if idx == 0:
            return arr[0]
        return arr[idx - 1]  # Value just below the target

    else:
        raise ValueError("Direction must be either 'above' or 'below'.")