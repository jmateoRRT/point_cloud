import pandas as pd
import numpy as np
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
