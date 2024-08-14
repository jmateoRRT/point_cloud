import pandas as pd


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
