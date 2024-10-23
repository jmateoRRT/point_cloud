import copy
import math
from typing import Union, List

import pandas as pd
import json
from scipy.interpolate import interp1d

from tqdm import tqdm

from src.helper_plotting import plot_xy_profiles, plot_profiles_with_horizontal_line, plot_xyz_profiles, \
    plot_fit_results
from src import logger
import numpy as np

from src.helper_functions import _displace_helper, _apply_rotation, show_methods, fit_profiles_to_curve, \
    _find_closest
from pathlib import Path

from IPython.display import display


class DataSetXYZ:
    """
    A class to handle operations for analyzing point cloud 3D data.
    This class provides functionality to read a dataset from a file, generate profile information
    based on x and z coordinates, and perform analysis such as selection, filtering, and rotation.
    """

    def __init__(self, filepath: str = None, column_names: list = None):
        """
        Initialize the DataSet instance and load the data if a file path is provided.

        Parameters:
        - filepath (str): Path to the data file (optional).
        - column_names (list): List of column names for the dataset (default ['x', 'z', 'y', 'scalar']).
        """
        if column_names is None:
            column_names = ['x', 'z', 'y', 'scalar']
        self.df = pd.DataFrame()  # Holds the dataset
        self.profiles = {}
        self.ZY_profiles = {}
        self.z_values = []  # Info about Z profiles
        self.selected_z_list = []  # Holds selected z_list
        self.fit_results_df = None  # Stores curve fitting results

        logger.info("Initializing DataSetXYZ class...")

        if filepath:
            self.filepath = filepath
            self.df = self._read_from_txt(self.filepath, column_names)

        self._generate_z_values()
        self.__repr__()

    def __repr__(self):
        """
        Provide a string representation of the DataSet instance, summarizing profile information.
        """
        if self.df.empty:
            return "Dataset is empty."
        self.selected_z_list = []
        self.select()
        self._generate_z_values()  # Ensure profile info is up to date

        info = (f"There are {self.z_values.size} XY profiles along the Z coordinate. "
                f"The Z range is {self.z_values.min()}, {self.z_values.max()}.")
        print(info)
        return info

    def _read_from_txt(self, filepath: str, column_names: list) -> pd.DataFrame:
        """
        Read the dataset from a file and load it into a pandas DataFrame.

        Parameters:
        - filepath (str): Path to the dataset file.
        - column_names (list): List of column names for the dataset.

        Returns:
        - pd.DataFrame: DataFrame containing the dataset.
        """
        logger.info(f'Reading data from "{Path(filepath).name}"...')
        df = pd.read_csv(filepath, sep=r'\s+', header=None, names=column_names)

        if len(column_names) != df.shape[1]:
            logger.warning(f"Expected {len(column_names)} columns but found {df.shape[1]}.")

        if "z" not in column_names:
            df['z'] = 0  # Add default z-coordinate for 2D data
            logger.info('Added a new column with z=0 for 2D data.')

        return df

    def _generate_z_values(self):
        """
        Calculate and store information about the XY profiles along the Z axis.
        """
        if self.df.empty:
            return "Dataset is empty."

        self.z_values = np.sort(self.df['z'].unique())


    def _get_z_intermediate_values(self, samples: int):
        """
        Get intermediate Z values by interpolating between the min and max Z coordinates.

        Parameters:
        - samples_number (int): Number of interpolated Z values to generate.

        Returns:
        - list: List of interpolated Z values.
        """
        min_z, max_z = self.df['z'].min(), self.df['z'].max()
        interpolated_values = np.linspace(min_z, max_z, samples)
        z_coord_list = [_find_closest(self.z_values, z) for z in interpolated_values]
        return z_coord_list

    def _add_df_to_profiles(self, z_list: list):
        # Filter out profiles that already exist
        z_list_filtered = [z for z in z_list if z not in self.profiles]

        # Check if there are no profiles to process
        if not z_list_filtered:
            return  # Exit the method if no profiles need to be processed

        # Use tqdm to show a progress bar for the filtered list
        for z in tqdm(z_list_filtered, desc="Processing selected profiles"):
            # Filter the DataFrame for the current 'z' value
            df_filtered = self.df.loc[self.df['z'] == z]
            # Drop the 'z' column and assign it back to df_filtered
            df_filtered = df_filtered.drop(columns='z')

            # Check if the filtered DataFrame is empty
            if df_filtered.empty:
                logger.warning(f"No data found for Z={z}.")
            else:
                self.profiles[z] = df_filtered

    def select(self, z_list: Union[str, List[float], None] = None, samples: int = 10):
        """
        """

        # Select z_list based on its value
        if z_list == "all":
            # Get all unique Z values from the dataset
            selected_z_list = sorted(self.df['z'].unique())

        elif z_list is None:
            # Get intermediate Z values if no z_list is provided
            selected_z_list = self._get_z_intermediate_values(samples)

        elif z_list is List:
            # Get closest Z values for the provided z_list
            selected_z_list = [_find_closest(self.z_values, z) for z in z_list]
        else:
            logger.warning('Argument z_list must be either a list, "all" or None')
            return

        if selected_z_list == self.selected_z_list:
            return self
        else:
            self.selected_z_list = selected_z_list
            self._add_df_to_profiles(self.selected_z_list)
            return self

    def extract_ZY_profiles(self, x_list: list[float]) -> dict:
        """
        Extracts ZY profiles from a 3D point cloud DataFrame based on given x coordinates.

        Parameters:
            x_list (list[float]): List of x coordinates for which ZY profiles are extracted.

        Returns:
            dict: A dictionary where each key is an x coordinate from x_list, and the value is
                  a DataFrame with 'z' and 'y' columns representing the 2D ZY profile.
        """
        # Dictionary to store the result
        ZY_profiles = {}

        # Extract unique z values from the DataFrame (since they are consistent)
        unique_z = self.z_values

        for x in x_list:
            # Filter DataFrame for rows where x is close to the desired value, or interpolate
            df_at_x = self.df[self.df['x'] == x]

            if not df_at_x.empty:
                # If exact x exists, simply take its corresponding Z and Y values
                zy_profile = df_at_x[['z', 'y']]
            else:
                # If exact x doesn't exist, interpolate
                # Group by z and interpolate across x values to get the desired y values for this x
                interpolated_y = []

                for z in unique_z:
                    df_at_z = self.df[self.df['z'] == z]  # All points at the current z
                    if len(df_at_z) > 1:
                        # Interpolation only if we have enough x points
                        interp_func = interp1d(df_at_z['x'], df_at_z['y'], fill_value='extrapolate')
                        y_interp = interp_func(x)  # Interpolate y value for this x
                    else:
                        # If there's not enough data for interpolation, we may need to handle it
                        y_interp = df_at_z['y'].values[0]  # Fallback to using the closest available y

                    interpolated_y.append(y_interp)

                # Create the profile DataFrame for this x
                zy_profile = pd.DataFrame({
                    'z': unique_z,
                    'y': interpolated_y
                })

            # Store the DataFrame in the dictionary with x as the key
            ZY_profiles[x] = zy_profile
            self.ZY_profiles[x] = zy_profile

        return ZY_profiles

    def copy_class(self):
        """
        Create a new instance of the class with the same attributes (deep copy).

        Returns:
        - DataSetXYZ: A new instance of the class with a deep copy of all attributes.
        """
        # Create a new instance of the class
        dataset_copy = self.__class__()

        # Deep copy all attributes from the current instance to the new instance
        dataset_copy.__dict__ = copy.deepcopy(self.__dict__)

        return dataset_copy

    def filter(self, xlim: tuple = None, ylim: tuple = None, zlim: tuple = None):
        """
        Filter the dataset based on x, y, and z coordinate ranges.

        Parameters:
        - xlim (tuple): Range for the 'x' coordinate as (min, max).
        - ylim (tuple): Range for the 'y' coordinate as (min, max).
        - zlim (tuple): Range for the 'z' coordinate as (min, max).

        Returns:
        - self: The filtered DataSet instance.
        """
        filtered_df = self.df

        if xlim:
            filtered_df = filtered_df[(filtered_df['x'] >= xlim[0]) & (filtered_df['x'] <= xlim[1])]

        if ylim:
            filtered_df = filtered_df[(filtered_df['y'] >= ylim[0]) & (filtered_df['y'] <= ylim[1])]

        if zlim:
            filtered_df = filtered_df[(filtered_df['z'] >= zlim[0]) & (filtered_df['z'] <= zlim[1])]

        self.df = filtered_df
        self.profiles = {}

        logger.info("Data has been filtered.")
        self.__repr__()
        return self

    def rotate(self, angle: float):
        """
        Rotate all profiles in the XY plane by a specified angle (in radians).

        Parameters:
        - angle (float): The rotation angle in radians.

        Returns:
        - self: The instance with rotated profiles.
        """
        cos_theta = np.cos(angle)
        sin_theta = np.sin(angle)

        x_new = self.df['x'] * cos_theta - self.df['y'] * sin_theta
        y_new = self.df['x'] * sin_theta + self.df['y'] * cos_theta

        self.df['x'], self.df['y'] = x_new, y_new
        logger.info(f"Profiles have been rotated by {np.degrees(angle)} degrees.")

        self.profiles = {}
        self.ZY_profiles = {}

        self.__repr__()
        return self

    def export_to_json(self, output_file='profiles.json'):
        """Exports profiles and fit results to a JSON file."""
        profiles_to_export = self.profiles
        try:
            # Convert profiles and fit results to dictionaries
            XY_profiles_dict = {name: df.to_dict(orient='list') for name, df in profiles_to_export.items()}
            # Convert the main DataFrame to a dictionary
            df_dict = self.df.to_dict(orient='list')

            ZY_profiles_dict = {name: df.to_dict(orient='list') for name, df in self.ZY_profiles.items()}
            # fit_results_dict = self.fit_results_df.to_dict(orient='list')  # Convert fit_results_df to dict

            # Combine both dictionaries into one structure
            export_data = {
                "XY_profiles": XY_profiles_dict,
                "fit_results": "",
                "df": df_dict
            }

            # Write the combined dictionary to the JSON file
            with open(output_file, 'w') as f:
                json.dump(export_data, f, indent=4)

            logger.info(f"Profiles and fit results successfully exported to {output_file}.")
        except Exception as e:
            logger.error(f"Error exporting profiles and fit results to JSON: {e}")

    def displace_along_y(self, offset: float):
        """
        Displace all profiles in the Y direction by a given offset.
        Parameters:
        - offset (float): The amount to displace the Y values.
        """
        self.df['y'] += offset
        logger.info(f"Displaced profiles along the Y-axis by {offset} units.")
        self.profiles = {}
        self.ZY_profiles = {}
        self.__repr__()
        return self

    def displace_along_x(self, offset: float):
        """
        Displace all profiles in the X direction by a given offset.
        Parameters:
        - offset (float): The amount to displace the X values.
        """
        self.df['x'] += offset
        logger.info(f"Displaced profiles along the X-axis by {offset} units.")
        self.profiles = {}
        self.ZY_profiles = {}
        self.__repr__()
        return self

    def plot(self, xlim: tuple = None, ylim: tuple = None, title: str = "2D profiles", open_fig: bool = False,
             only_fit: bool = False):
        """
        Plot the selected profiles in the XY plane.

        Parameters:
        - xlim (tuple): X-axis limits for the plot.
        - ylim (tuple): Y-axis limits for the plot.
        - title (str): Plot title (default "2D profiles").
        - open_fig (bool): Whether to open the figure window (default False).
        """
        profiles_to_plot = {z: self.profiles[z] for z in self.selected_z_list if z in self.profiles}

        if profiles_to_plot:
            plot_xy_profiles(profiles_to_plot, xlim, ylim, title, open_fig, only_fit)
        else:
            logger.info("No profiles selected. Nothing to plot.")

    def plotZY(self, xlim: tuple = None, ylim: tuple = None, title: str = "ZY profiles", open_fig: bool = False,
               only_fit: bool = False, x_list: list =None):

        if x_list is None:
            x_list = [0]
        profiles_to_plot = self.extract_ZY_profiles(x_list)
        plot_xy_profiles(profiles_to_plot, xlim, ylim, title, open_fig, only_fit, ZY=True)

    def fit_to_curve(self, plot: bool = False, p0: list = None, maxfev=2000, bounds=(-np.inf, np.inf)):
        """
        Fit selected profiles to a curve.

        Parameters:
        - plot (bool): Whether to plot the fitting results (default False).
        - p0 (list): Initial guess for fitting parameters.
        - maxfev (int): Maximum function evaluations (default 2000).
        - bounds (tuple): Bounds for the fitting parameters (default (-np.inf, np.inf)).
        """
        profiles_to_fit = {z: self.profiles[z] for z in self.selected_z_list if z in self.profiles}
        profiles_fitted, self.fit_results_df = fit_profiles_to_curve(profiles_to_fit, plot, p0, maxfev, bounds)

    def plot_XYZ(self):
        """
        Plot the dataset in 3D (XYZ).
        """
        # TODO
        plot_xyz_profiles(self.df)

    def show_methods(self):
        """
        Display the available methods and their descriptions.
        """
        show_methods(self)


class ProfilesXY:
    def __init__(self, txt_files: list = None, json_file: str = None, custom_dir: str = None):
        """
        Initializes the class by reading the first 2 columns (x, y) of the provided files,
        filtering out rows where both x and y are zero, and storing the data.
        """

        self.profiles = {}
        self.fit_results_df = pd.DataFrame()  # It will store the curves fitted data when fit_to_curve is called
        self.selected_profiles = None  # Store selected profiles for method chaining
        if txt_files:
            self.import_txt_files(txt_files, custom_dir)
        if json_file:
            self.import_from_json(json_file, custom_dir)

    def _get_profiles(self):
        """Helper to get either selected profiles or all profiles if none are selected."""
        return self.selected_profiles if self.selected_profiles else self.profiles

    def select(self, names: list = None):
        """Selects specific profiles for further operations. If None, operate on all profiles."""
        if names is None:
            self.selected_profiles = self.profiles
        else:
            if names is str:
                # In case just the name was typed
                self.selected_profiles = {names: self.profiles[names]}
            else:
                self.selected_profiles = {name: self.profiles[name] for name in names if name in self.profiles}
        return self

    def info(self):
        """
        Prints a summary table of the profiles with the name, number of points,
        and the range of x-axis values.
        """
        if not self.profiles:
            logger.warning("No profiles loaded.")
            return

        profile_data = []
        for name, df in self.profiles.items():
            points = len(df)
            x_min, x_max = df['x'].min(), df['x'].max()
            profile_data.append((name, points, x_min, x_max))

        df_info = pd.DataFrame(profile_data, columns=['Profile', 'Points', 'X Min', 'X Max'])

        print("\nProfile Information:")
        display(df_info)

    def fit_info(self):
        """
        """
        if self.fit_results_df.empty:
            logger.warning("No curve fitting data.")
            return

        display(self.fit_results_df)
        plot_fit_results(self.fit_results_df, fit_type='gaussian')
        self.plot(only_fit=True)

    def subtract(self, profile1: str, profile2: str, delete_originals: bool = False, name: str = None):
        """
        Subtracts the y-values of `profile2` from `profile1` based on aligned x-values.
        Uses interpolation for non-matching x-values to avoid data loss.

        Parameters:
        - profile1: The name of the first profile (minuend).
        - profile2: The name of the second profile (subtrahend).
        - name: The name of the resulting profile (optional). If not provided, a default name is generated.
        - delete_originals: If True, deletes profile1 and profile2 after subtraction.
        """
        if profile1 not in self.profiles or profile2 not in self.profiles:
            logger.error(f"One or both profiles not found: {profile1}, {profile2}")
            return

        df1 = self.profiles[profile1]
        df2 = self.profiles[profile2]

        # Perform an outer join on the 'x' column to include all x-values from both profiles
        merged = pd.merge(df1, df2, on='x', how='outer', suffixes=('_1', '_2'))

        # Sort by x-values to prepare for interpolation
        merged = merged.sort_values(by='x')

        # Interpolate missing y-values for both profiles
        merged['y_1'] = merged['y_1'].interpolate(method='linear')
        merged['y_2'] = merged['y_2'].interpolate(method='linear')

        # Replace NaNs at the edges with forward/backward fill, using ffill() and bfill()
        merged['y_1'] = merged['y_1'].ffill().bfill()
        merged['y_2'] = merged['y_2'].ffill().bfill()

        # Subtract the y-values of profile2 from profile1
        merged['y'] = merged['y_1'] - merged['y_2']

        # Store the result as a new profile
        if not name:
            name = profile1 + "_minus_" + profile2
        self.profiles[name] = merged[['x', 'y']]

        # Optionally delete the original profiles
        if delete_originals:
            del self.profiles[profile1]
            del self.profiles[profile2]
            logger.info(f"Deleted profiles '{profile1}' and '{profile2}' after subtraction.")

        logger.info(f"Subtracted profile '{profile2}' from '{profile1}' and created '{name}'.")

        return self

    def copy_class(self):
        """Create a new instance with the same attributes (deep copy of profiles)."""
        profiles_copy = ProfilesXY()
        profiles_copy.profiles = copy.deepcopy(self.profiles)
        return profiles_copy

    def list_profiles(self):
        """Returns a list of available profile names."""
        return list(self.profiles.keys())

    def append_df(self, df, name: str):
        """Appends a profile from a DataFrame, filtering rows where both x and y are 0.0."""
        df_filtered = df[(df['x'] != 0.0) | (df['y'] != 0.0)]
        if df_filtered.empty:
            logger.warning(f"Data frame for {name} has no valid data after filtering.")
        self.profiles[name] = df_filtered
        return self

    def remove(self):
        profiles_to_delete = self._get_profiles()  # Assuming this method retrieves profiles
        for name in profiles_to_delete.keys():

            # Delete from dict
            if name in self.profiles:
                del self.profiles[name]
                logger.info(f"Profile '{name}' successfully deleted.")
            else:
                logger.warning(f"Profile '{name}' not found in self.profiles.")

            # Delete corresponding rows from self.fit_results_df
            if not self.fit_results_df.empty and 'Profile_name' in self.fit_results_df.columns:
                # Filter out rows where 'Profile_name' matches the profile to delete
                initial_row_count = len(self.fit_results_df)
                self.fit_results_df = self.fit_results_df[self.fit_results_df['Profile_name'] != name]
                final_row_count = len(self.fit_results_df)

                if final_row_count < initial_row_count:
                    logger.info(f"Rows for profile '{name}' successfully deleted from self.fit_results_df.")
                else:
                    logger.warning(f"No rows found for profile '{name}' in self.fit_results_df.")
            else:
                logger.warning("fit_results_df is empty or 'Profile_name' column not found.")

    def import_txt_files(self, filenames: list = None, custom_dir: str = None):
        """Internal method to load and filter data from each file. It will read the first 2 columns [x,y]"""
        if filenames is None:
            logger.info(f"No filenames were given")
            return

        # Use current working directory if no custom_dir is provided
        directory = Path(custom_dir) if custom_dir else Path.cwd()

        successful_files = 0
        for filename in filenames:
            try:
                # Create full path using the directory (either custom or current)
                path = directory / filename

                # Strip extension to get the profile name
                name = path.stem

                if not path.exists():
                    logger.warning(f"File not found: {name}")
                    continue

                # Load the data into a DataFrame
                logger.info(f'Reading data from "{name}"...')
                df = pd.read_csv(path, sep=r'\s+', header=None, names=['x', 'y'], usecols=[0, 1], index_col=False)

                # Filter rows where both x and y are 0.0
                logger.info(f'Removing zero rows')
                df_filtered = df[(df['x'] != 0.0) | (df['y'] != 0.0)]

                if df_filtered.empty:
                    logger.warning(f"File {name} has no valid data after filtering.")
                    continue

                self.profiles[name] = df_filtered
                successful_files += 1
            except Exception as e:
                logger.error(f"Error loading file {filename}: {e}")

        print(f"Loaded {successful_files} profiles out of {len(filenames)} files.")
        self.info()
        return self

    def export_to_json(self, output_file='XY_profiles.json'):
        """Exports profiles and fit results to a JSON file."""
        profiles_to_export = self._get_profiles()  # Assuming this method retrieves profiles
        try:
            # Convert profiles and fit results to dictionaries
            profiles_dict = {name: df.to_dict(orient='list') for name, df in profiles_to_export.items()}
            fit_results_dict = self.fit_results_df.to_dict(orient='list')  # Convert fit_results_df to dict

            # Combine both dictionaries into one structure
            export_data = {
                "profiles": profiles_dict,
                "fit_results": fit_results_dict
            }

            # Write the combined dictionary to the JSON file
            with open(output_file, 'w') as f:
                json.dump(export_data, f, indent=4)

            logger.info(f"Profiles and fit results successfully exported to {output_file}.")
        except Exception as e:
            logger.error(f"Error exporting profiles and fit results to JSON: {e}")

    def import_from_json(self, input_file='profiles.json', custom_dir=None):
        """
        Imports profiles and fit results from a JSON file and appends them to the current profiles and fit_results_df.

        Parameters:
        - input_file (str): The name of the JSON file to import from.
        - custom_dir (str, optional): The directory where the JSON file is located. Defaults to the current working directory.
        """
        try:
            # Create a Path object for the input file
            input_path = Path(custom_dir) / input_file if custom_dir else Path(input_file)

            # Load the JSON file
            with input_path.open('r') as f:
                data = json.load(f)

            # Extract profiles and fit results
            profiles_dict = data.get("profiles", {})
            fit_results_dict = data.get("fit_results", {})

            # Append profiles to self.profiles
            for name, profile_data in profiles_dict.items():
                profile_df = pd.DataFrame(profile_data)  # Convert the dictionary to a DataFrame
                if name in self.profiles:
                    logger.warning(f'The profile "{name}" already existed and will be overwritten')
                self.profiles[name] = profile_df

            # Convert fit_results_dict to a DataFrame
            fit_results_df = pd.DataFrame(fit_results_dict)

            # Append the fit_results_df to self.fit_results_df if it's not empty
            if not self.fit_results_df.empty:
                self.fit_results_df = pd.concat([self.fit_results_df, fit_results_df], ignore_index=True)
            else:
                self.fit_results_df = fit_results_df
            print(f'Profiles and fit results successfully imported from "{input_path}".')

        except Exception as e:
            logger.error(f"Error importing profiles and fit results from JSON: {e}")

    def displace_along_x(self, value: float):
        """Displaces selected profiles or all profiles along the X axis."""
        profiles_to_displace = self._get_profiles()
        _displace_helper(profiles_to_displace, 'x', value)
        return self

    def displace_along_y(self, value: float):
        """Displaces selected profiles or all profiles along the Y axis."""
        profiles_to_displace = self._get_profiles()
        _displace_helper(profiles_to_displace, 'y', value)
        return self

    def plot(self, xlim: tuple = None, ylim: tuple = None, title: str = None, open_fig: bool = False, only_fit=False):
        """Plots the currently selected profiles or all profiles by default."""
        profiles_to_plot = self._get_profiles()

        plot_xy_profiles(profiles_to_plot, xlim, ylim, title, open_fig, only_fit)

    def rotate(self, angle=None, replace: bool = False):
        profiles_to_filter = self._get_profiles()
        if not profiles_to_filter:
            logger.warning("No profiles available for filtering.")
            return self

        if angle is None:
            logger.warning("No angle provided for rotation.")
            return

        rotated_dict = {}
        for name, df in profiles_to_filter.items():
            if name in self.profiles:
                df = self.profiles[name]

                # Apply rotation and plot
                rotated_dict[name] = _apply_rotation(df, angle)
                if replace:
                    # Replace the original profile with the rotated one
                    self.profiles[name] = rotated_dict[name]
                    print(f"{name} has been rotated by {math.degrees(angle)} degrees and overwritten.")

                logger.info(f"Profile {name} rotated by {math.degrees(angle)} degrees.")
            else:
                logger.warning(f"Profile {name} not found.")

        if not replace:
            plot_xy_profiles(rotated_dict, title="Rotated profiles")
        return self

    def filter(self, xlim=None, ylim=None, minus=False):
        """Filters the selected profiles or all profiles by default."""

        profiles_to_filter = self._get_profiles()
        if not profiles_to_filter:
            logger.warning("No profiles available for filtering.")
            return self

        for name, df in profiles_to_filter.items():
            if xlim is not None:
                x_min, x_max = xlim
                df = df[(df['x'] >= x_min) & (df['x'] <= x_max)]
            if ylim is not None:
                y_min, y_max = ylim
                df = df[(df['y'] >= y_min) & (df['y'] <= y_max)]
            if minus:
                df['y'] = -df['y']
            self.profiles[name] = df

        return self  # Return self to allow method chaining

    def fit_to_curve(self, plot: bool = False, p0: list = None, maxfev=2000, bounds=(-np.inf, np.inf)):
        """
        """

        profiles_to_fit = self._get_profiles()
        self.profiles, self.fit_results_df = fit_profiles_to_curve(profiles_to_fit, plot, p0, maxfev, bounds)
        self.fit_info()

    def horizontal_line(self, y_value, xlim: tuple = None, ylim: tuple = None):
        """
        Plots a horizontal line at the given Y coordinate and calculates the areas
        above and below that line for each profile. The results are printed in a table.

        Parameters:
        - y_value: The Y coordinate at which to plot the horizontal line.
        - selected_names: List of profiles to calculate. If None, all profiles are considered.
        - xlim: Tuple specifying x-axis limits.
        - ylim: Tuple specifying y-axis limits.
        """
        profiles_to_use = self._get_profiles()
        if not profiles_to_use:
            logger.warning("No profiles available for filtering.")
            return self

        area_data = []

        for name, df in profiles_to_use.items():
            if name in self.profiles:
                df = self.profiles[name]

                # Calculate areas above and below the line
                area_above = ((df['y'] - y_value)[df['y'] > y_value]).sum()
                area_below = ((y_value - df['y'])[df['y'] < y_value]).sum()

                # Store results
                area_data.append((name, area_above, area_below))
            else:
                logger.warning(f"Profile {name} not found.")

        # Display area results in a DataFrame
        df_areas = pd.DataFrame(area_data, columns=['Profile', 'Area Above', 'Area Below'])
        print("\nArea Calculation Results:")
        display(df_areas)  # Assuming you're in a notebook

        # Call the helper function to plot with Plotly
        plot_profiles_with_horizontal_line(profiles_to_use, y_value, xlim=xlim, ylim=ylim)

    def show_methods(self):
        """
        Dynamically retrieves and displays available methods with their docstrings (descriptions).
        """
        show_methods(self)
        """
        print("\nAvailable Methods and Descriptions:")
        for method_name in dir(self):
            # Skip private methods and attributes (those starting with '_')
            if not method_name.startswith('_'):
                method = getattr(self, method_name)
                if callable(method):
                    docstring = method.__doc__.strip() if method.__doc__ else "No description available."
                    print(f"- {method_name}(): {docstring}")
        """
