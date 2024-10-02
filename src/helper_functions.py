import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from IPython.display import display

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


def _displace_helper(profiles: dict, axis: str, value: float, selected_names: list = None):
    """
    Helper function to displace profiles along a given axis (either 'x' or 'y') by a certain value.

    Parameters:
    - profiles: Dictionary of profiles (name -> DataFrame).
    - axis: 'x' or 'y', axis along which to displace.
    - value: Amount to displace the profiles by.
    - selected_names: List of profiles to displace. If None, all profiles will be displaced.
    """
    if selected_names is None:
        selected_names = profiles.keys()

    for profile in selected_names:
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


def _fit_profiles_to_curve(profiles: dict, p0: list = None, maxfev=2000, bounds=(-np.inf, np.inf)):
    """
    Performs Gaussian curve fitting for selected profiles.
    Displays the parameters: sigma, mu, and amplitude.
    Optionally plots the Gaussian fit alongside the original profiles.

    Parameters:
    - selected_profiles: List of profiles to fit. If None, all profiles are considered.
    - p0: Initial guesses [amplitude_guess, mu_guess, sigma_guess] for the parameters (amplitude, mean or center,
     sigma or std. dev.). If None, default values are used: [y_data.min(), x_data.mean(), np.std(x_data)].
    - maxfev: Maximum number of function evaluations during the fit.
    - bounds: Bounds for the parameters. Use (lower_bounds, upper_bounds) tuple to constrain fitting parameters.
    """

    names = profiles.keys()
    fit_results = []
    plt.figure(figsize=(10, 6))

    for name in names:
        df = profiles[name]
        x_data, y_data = df['x'], df['y']

        # Use provided initial guesses or default values
        if p0 is None:
            # Default: amplitude = max(y), mu = mean(x), sigma = std(x)
            p0 = [y_data.min(), x_data.mean(), np.std(x_data)]

        try:
            # Perform curve fitting with user-defined bounds and maxfev
            popt, pcov = curve_fit(gauss_function, x_data, y_data, p0=p0, maxfev=maxfev, bounds=bounds)
            a, mu, sigma = popt

            # Store the fitting results
            fit_results.append((name, a, mu, sigma))

            # Plot original and fitted data
            plt.plot(x_data, y_data, label=f"{name} (original)")
            plt.plot(x_data, gauss_function(x_data, *popt), '--', label=f"{name} (fit)")

        except RuntimeError as e:
            logger.error(f"Curve fitting failed for {name}: {e}")
            continue

    # Display the fitting results in a DataFrame
    df_fit = pd.DataFrame(fit_results, columns=['Profile', 'Amplitude (a)', 'Mean (mu)', 'Std Dev (sigma)'])
    print("\nCurve Fit Results:")
    display(df_fit)

    # Show the plot with original and fitted profiles
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('Gaussian Curve Fitting')
    plt.legend()
    plt.grid(True)
    plt.show()
