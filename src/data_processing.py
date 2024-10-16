import copy
import math

import pandas as pd
import json

from src.helper_plotting import plot_xy_profiles, plot_profiles_with_horizontal_line, plot_xyz_profiles, \
    plot_fit_results
from src import logger
import numpy as np

from src.helper_functions import _displace_helper, _apply_rotation, show_methods, fit_profiles_to_curve
import matplotlib.pyplot as plt
from pathlib import Path

from IPython.display import display


class DataSetXYZ:
    """
    A class to handle operations for analyzing point cloud 3D data.
    This class provides functionality to read a dataset from a file, generate profile information
    based on x and z coordinates, and find the closest coordinate values for analysis.
    """

    def __init__(self, filepath: str = None, column_names: list = ['x', 'z', 'y', 'scalar'], df=None):
        """
        Initialize the DataSet instance and load the data.
        """
        logger.info("Initializing DataSet class...")
        self.df = pd.DataFrame()
        self.profiles_info = {}
        if filepath:
            self.filepath = filepath
            self.filename = Path(filepath).name

            try:
                self.df = self._read_df(column_names)
            except FileNotFoundError as e:
                logger.error(f"File not found: {e}")
                raise
            except Exception as e:
                logger.error(f"Error reading the file: {e}")
                raise
        elif df is not None:
            self.df = df

        self._generate_profiles_info()
        self.__repr__()

    def __repr__(self):
        """
        Provide a string representation of the DataSet instance, summarizing profile information.
        """
        self._generate_profiles_info()
        info = (f'"There are '
                f"{self.profiles_info["z_values"]} XY profiles along the Z coordinate. The Z range is {self.profiles_info["range_z"]}")
        print(info)

    def _read_df(self, column_names: list) -> pd.DataFrame:
        """
        Read the dataset from the file and load it into a pandas DataFrame.
        """
        logger.info(f'Reading data from "{self.filename}"...')
        df = pd.read_csv(self.filename, sep=r'\s+', header=None, names=column_names)

        if len(column_names) != df.shape[1]:
            logger.warning(f"You assumed the data has {len(column_names)} columns but it has {df.shape[1]} instead")
        if "z" in column_names:
            logger.info(f'3D data was correctly read. '
                        f'The shape of the matrix is {df.shape[0]} rows x {df.shape[1]} columns')
        else:
            df['z'] = 0  # We create a z coordinate for reference
            logger.info(f'2D data was correctly read. A new column with z=0 was added '
                        f'The shape of the matrix is {df.shape[0]} rows x {df.shape[1]} columns')

        return df

    def _generate_profiles_info(self):
        """
        Calculate and return information about how many XY profiles along how long Z range we have
        """
        unique_values_z_axis = self.df['z'].nunique()
        min_z, max_z = self.df['z'].min(), self.df['z'].max()
        range_z = (min_z, max_z)

        # Generate 10 equally spaced values between min and max
        interpolated_values = np.linspace(min_z, max_z, 10)
        interpolated = []

        for z in interpolated_values:
            closest_z = self._get_closest_z_value(z)
            interpolated.append(closest_z)

        self.profiles_info = {"z_values": unique_values_z_axis,
                              "range_z": range_z,
                              "interpolated": interpolated}

    def _get_closest_z_value(self, z_coord: float) -> float:
        """
        Find the closest Z value less than or equal to the given coordinate.
        Returns None if no valid Z value is found.
        """
        if z_coord is None:
            print("Warning: z_coord is None, skipping this value.")
            return None

        # Filter out None values from the z column
        unique_values = sorted([val for val in self.df["z"].unique() if val is not None], reverse=True)

        # Loop through the sorted values and find the closest match
        for val in unique_values:
            if val <= z_coord:
                return val
        return None

    def copy_class(self):
        """Create a new instance with the same attributes (deep copy of profiles)."""
        dataset_copy = DataSetXYZ(df=self.df)
        dataset_copy.filename = copy.deepcopy(self.filename)
        return dataset_copy

    def filter(self, xlim: tuple = None, ylim: tuple = None, zlim: tuple = None):
        """
        Helper function to filter the dataframe by given x and y ranges.

        Parameters:
        - x_lim (tuple): A tuple specifying the (min, max) range for the 'x' column.
        - y_lim (tuple): A tuple specifying the (min, max) range for the 'y' column.

        Returns:
        - self: The instance with the dataframe filtered by the given ranges.
        """
        # TODO I read growing df is a bad practice
        # https://stackoverflow.com/questions/13784192/creating-an-empty-pandas-dataframe-and-then-filling-it

        filtered_df = self.df

        # Apply X-axis filter if provided
        if xlim is not None:
            filtered_df = filtered_df[(filtered_df['x'] >= xlim[0]) & (filtered_df['x'] <= xlim[1])]

        # Apply Y-axis filter if provided
        if ylim is not None:
            filtered_df = filtered_df[(filtered_df['y'] >= ylim[0]) & (filtered_df['y'] <= ylim[1])]

        # Apply Y-axis filter if provided
        if zlim is not None:
            filtered_df = filtered_df[(filtered_df['z'] >= zlim[0]) & (filtered_df['z'] <= zlim[1])]

        # Update the dataframe in the class
        self.df = filtered_df
        self.__repr__()
        return self

    def rotate(self, angle: float):
        """
        Rotate all profiles in the XY plane by a specified angle theta (in radians).

        Parameters:
        - theta (float): The rotation angle in radians.

        This method updates the x and y columns in the DataFrame to their new values after rotation.
        """
        # Apply the rotation matrix to x and y columns
        cos_theta = np.cos(angle)
        sin_theta = np.sin(angle)

        # Perform the rotation
        x_new = self.df['x'] * cos_theta - self.df['y'] * sin_theta
        y_new = self.df['x'] * sin_theta + self.df['y'] * cos_theta

        # Update the DataFrame with new values
        self.df['x'] = x_new
        self.df['y'] = y_new

        # Update profiles info
        self._generate_profiles_info()
        print(f"Profiles have been rotated by {np.degrees(angle)} degrees.")

    def plot_XY(self, z_coords: tuple = None, xlim: tuple = None, ylim: tuple = None, title: str = "2D profiles",
                open_fig: bool = False):
        profiles = {}
        if not z_coords:
            z_coords = self.profiles_info["interpolated"]
            for z in z_coords:
                profiles[z] = self.extract_XY_to_df(z)

        else:
            for z in z_coords:
                closest_z = self._get_closest_z_value(z)
                if closest_z is not None:
                    profiles[closest_z] = self.extract_XY_to_df(closest_z)
                else:
                    print(f"Info: No valid Z found for z_coord: {z}. Skipping.")

        if profiles:
            plot_xy_profiles(profiles, xlim, ylim, title, open_fig)
        else:
            print("Info: No valid Z values found. Nothing to plot.")

    def extract_XY_to_df(self, z_coord=0, save_txt=False, x_range=None, y_range=None):
        """
        Extract the XY profile at specified Z coordinate, plot them, and optionally save to .txt files.

        Parameters:
            z_coord (float): Z coordinate for which to extract XY profile.
            save_txt (bool): If True, save the XY profiles to .txt files.
            x_range (tuple): Optional tuple specifying the (min, max) x range to filter.
            y_range (tuple): Optional tuple specifying the (min, max) y range to filter.
        """

        z = self._get_closest_z_value(z_coord)
        df_filtered = self.df[self.df['z'] == z]

        if df_filtered.empty:
            logger.warning(f"No data found for Z={z}")

        if x_range or y_range:
            # Apply filtering based on x_range and y_range
            df_filtered = self.filter(df_filtered, x_range, y_range)

        x_values = df_filtered['x'].values
        y_values = df_filtered['y'].values

        # Optionally save to .txt
        if save_txt:
            filename = f"{Path(self.filepath).stem}_2D_profile_Zcoord={z}.txt"
            with open(filename, 'w') as f:
                for x, y in zip(x_values, y_values):
                    f.write(f"{x}   {y}\n")
            print(f"Saved profile to {filename}")

        return df_filtered

    def fit_profiles_to_curve(self, z_coords: tuple = None, plot: bool = False, p0: list = None, fit_type='gaussian',
                              maxfev=2000, bounds=(-np.inf, np.inf)):
        # TODO docstring

        profiles = {}
        if not z_coords:
            z_coords = self.profiles_info["interpolated"]
            for z in z_coords:
                profiles[z] = self.extract_XY_to_df(z)

        elif z_coords == "all":
            z_coords = sorted([val for val in self.df["z"].unique() if val is not None], reverse=True)
            for z in z_coords:
                profiles[z] = self.extract_XY_to_df(z)

        else:
            for z in z_coords:
                z = self._get_closest_z_value(z)
                profiles[z] = self.extract_XY_to_df(z)

        fit_profiles_to_curve(profiles, plot, p0, maxfev, bounds, fit_type)

    def plot_XYZ(self, z_coords=None, xlim=None, ylim=None, title=None, open_fig: bool = False):
        """
        Extract XYZ profiles at specified Z coordinates, plot them in 3D using Plotly, and optionally save to .txt files.

        Parameters:
            z_coords (list): List of Z coordinates for which to extract XY profiles.
            xlim (tuple): Limits for the X-axis (optional).
            ylim (tuple): Limits for the Y-axis (optional).
            title (str): Title of the plot (optional).
        """
        # TODO Change interpolate interval with arguments
        if not z_coords:
            z_coords = self.profiles_info["interpolated"]

        x_values_list = []
        y_values_list = []
        z_values_list = []

        for z in z_coords:
            # Find the closest Z value from the data
            z = self._get_closest_z_value(z)
            df_filtered = self.df[self.df['z'] == z]

            if df_filtered.empty:
                print(f"No data found for Z={z}")
                continue

            # Extract X, Y, Z values
            x_values = df_filtered['x'].values
            y_values = df_filtered['y'].values
            z_values = [z] * len(x_values)  # Constant Z value for the current profile

            # Append the values for plotting
            x_values_list.append(x_values)
            y_values_list.append(y_values)
            z_values_list.append(z_values)

        # Plot the profiles using Plotly
        plot_xyz_profiles(z_coords, x_values_list, y_values_list, z_values_list, xlim=xlim, ylim=ylim, title=title,
                          open_fig=open_fig)

    def show_methods(self):
        """
        Dynamically retrieves and displays available methods with their docstrings (descriptions).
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
