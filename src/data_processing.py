import copy
import math
from typing import Union, List

import json
import numpy as np
import pandas as pd

from src.helper_functions import _get_z_intermediate_values, _calculate_z_limits, _read_from_txt, _interpolate_df, \
    displace_df
from src.helper_plotting import plot_xy_profiles, plot_profiles_with_horizontal_line, plot_fit_results
from src import logger

from src.helper_functions import _displace_profiles, _apply_rotation, show_methods, fit_profiles_to_curve, \
    find_closest, filter_dataframe, rotate_dataframe, generate_profiles
from pathlib import Path

from IPython.display import display


class DataSetXYZ:
    """
    A class to handle operations for analyzing point cloud 3D data.
    This class provides functionality to read a dataset from a file or JSON,
    generate profile information, and perform various data manipulations.
    """

    def __init__(self, filepath: str = None, column_names: list = None):
        """
        Initialize the DataSetXYZ instance and load the data from a txt or JSON file.

        Parameters:
        - filepath (str): Path to the data file (txt or JSON).
        - column_names (list): List of column names for the dataset (default ['x', 'z', 'y', 'scalar']).
        """
        if column_names is None:
            column_names = ['x', 'z', 'y', 'scalar']

        self.df_original = pd.DataFrame()  # Holds the original dataset
        self.df_interpolated = pd.DataFrame()  # Holds the interpolated dataset
        self.XY_profiles_original = {}  # Dict to store XY profiles
        self.XY_profiles_interpolated = {}  # Dict to store XY profiles
        self.ZY_profiles = {}  # Dict to store ZY profiles
        self.z_values_original = np.array([])  # Info about Z profiles
        self.z_values = np.array([])  # Info about Z profiles
        self.z_list_selected = []  # Holds selected z_list
        self.source_selected = ""
        self.fit_results = None  # Stores curve fitting results
        self.profiles_fitted = {}
        self.fit_overview = None
        self.file_name = "DataSet"

        if filepath:
            self.filepath = filepath
            file_extension = Path(filepath).suffix.lower()

            # Load data based on file type
            if file_extension == ".json":
                self._from_json(filepath)
            elif file_extension == ".txt":
                self.df_original = _read_from_txt(filepath, column_names)
                self._generate_profiles()
                self.file_name = Path(filepath).stem
            else:
                raise ValueError("Unsupported file format. Please provide a .txt or .json file.")

    @classmethod
    def _from_json(cls, json_path: str):
        """
        Initialize an instance of DataSetXYZ from a JSON file.

        Parameters:
        - json_path (str): Path to the JSON file with instance data.
        """
        with open(json_path, 'r') as json_file:
            data = json.load(json_file)

        # Create an instance and populate it with data from JSON
        instance = cls()
        if data.get('df_original'):
            instance.df_original = pd.DataFrame.from_dict(data['df_original'])
        if data.get('df_interpolated'):
            instance.df_interpolated = pd.DataFrame.from_dict(data['df_interpolated'])
        instance.XY_profiles_original = data.get('XY_profiles_original', {})
        instance.XY_profiles_interpolated = data.get('XY_profiles', {})
        instance.ZY_profiles = data.get('ZY_profiles', {})
        instance.z_values = np.array(data.get('z_values', []))
        instance.fit_results = data.get('fit_results')
        instance.fit_overview = data.get('stats_gauss')
        instance.file_name = data.get('file_name', "DataSet")
        print(f"DataSetXYZ instance initialized from {json_path}")
        return instance

    def _generate_profiles(self):
        """
        Generate XY and ZY profiles from the dataset if they haven't been generated.
        """

        if not self.df_original.empty and not self.XY_profiles_original:
            logger.info("Generating XY profiles from original DataFrame")
            self.XY_profiles_original = generate_profiles(self.df_original, 'z')
            self.z_values_original = np.sort(self.df_original['z'].unique())
            info = (f"There are {self.z_values_original.size} XY original profiles along the Z coordinate. "
                    f"The Z range is [{self.z_values_original.min()}, {self.z_values_original.max()}].")
            print(info)

        if not self.df_interpolated.empty and not self.XY_profiles_interpolated:
            logger.info("Generating XY profiles from interpolated DataFrame")
            self.XY_profiles_interpolated = generate_profiles(self.df_interpolated, 'z')
            self.ZY_profiles = generate_profiles(self.df_interpolated, 'x')
            self.z_values = np.sort(self.df_interpolated['z'].unique())
            info = (f"There are {self.z_values.size} XY interpolated profiles along the Z coordinate. "
                    f"The Z range is [{self.z_values.min()}, {self.z_values.max()}].")
            print(info)

    def _reset_calculations(self):
        self.df_interpolated = pd.DataFrame()  # Reset interpolated data
        self.XY_profiles_interpolated = {}
        self.ZY_profiles = {}

        self.XY_profiles_original = {}  # Reset original profiles
        logger.info("Original data has been modified. Interpolation has to be performed again.")

    def select(self, samples: Union[int, str] = 10, z_range: tuple[float, float] = None, original: bool = False):
        """
        Select the Z values for profiles to plot or analyze.

        Parameters:
        - samples (Union[int, str]): Number of Z values to select (default 10) within the z_range, or 'all' to select all values.
        - z_range (Tuple[float, float], optional): Tuple specifying (min, max) range of Z values to select.
        - original (bool): If True, uses original data (df_original). If False, uses interpolated data (df_interpolated).
        """

        # Determine the data source based on 'original' flag
        if original:
            df, z_values = self.df_original, self.z_values_original
        else:
            if self.df_interpolated.empty:
                logger.info("Notice: Interpolated data is not available. Original data will be selected. "
                            "You may want to perform interpolation using the 'interpolate' method.")
                df, z_values = self.df_original, self.z_values_original
                original = True
            else:
                df, z_values = self.df_interpolated, self.z_values

        # Check if the selected data is available
        if df.empty:
            logger.warning("No data available. Please ensure data is loaded.")
            return

        # Ensure profiles are generated if necessary
        self._generate_profiles()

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
            return

        # Store the selected Z list
        self.z_list_selected = selected_z_list
        self.source_selected = "original" if original else "interpolated"  # Track last selection
        return self

    def interpolate(self, x_res: float = 0.1, z_res: int = 0.1):
        """
        Interpolate the original dataset to ensure consistent resolution along X and Z axes.
        """
        self.XY_profiles_interpolated = {}
        self.ZY_profiles = {}
        self.source_selected = ""

        self.df_interpolated = _interpolate_df(self.df_original, x_res, z_res)

        self._generate_profiles()  # Re-generate profiles after interpolation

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
        logger.info("DataSetXYZ class copied")

        return dataset_copy

    def filter(self, xlim: tuple = None, ylim: tuple = None, zlim: tuple = None):
        """Filter the dataset based on x, y, and z coordinate ranges."""
        self.df_original = filter_dataframe(self.df_original, xlim, ylim, zlim)

        self._reset_calculations()
        return self

    def rotate(self, angle: float):
        """Rotate all profiles in the XY plane by a specified angle (in radians)."""
        self.df_original = rotate_dataframe(self.df_original, angle)

        self._reset_calculations()
        return self

    def to_json(self, json_path: str = None):
        """
        Export the relevant attributes to a JSON file.

        Parameters:
        - json_path (str): Path where the JSON file will be saved.
        """
        json_path = self.file_name+".json" if not json_path else json_path

        # Prepare export_data with JSON-serializable formats
        export_data = {
            'df_original': self.df_original.to_dict(orient='list') if not self.df_original.empty else None,
            'df_interpolated': self.df_interpolated.to_dict(orient='list') if not self.df_interpolated.empty else None,
            'XY_profiles_original': {k: v.to_dict(orient='list') if isinstance(v, pd.DataFrame) else v
                                     for k, v in self.XY_profiles_original.items()},
            'XY_profiles': {k: v.to_dict(orient='list') if isinstance(v, pd.DataFrame) else v
                            for k, v in self.XY_profiles_interpolated.items()},
            'ZY_profiles': {k: v.to_dict(orient='list') if isinstance(v, pd.DataFrame) else v
                            for k, v in self.ZY_profiles.items()},
            'fit_results': self.fit_results.to_dict(orient="records"),
            'fit_overview': self.fit_overview.to_dict(orient="records"),
            'file_name': self.file_name
        }

        # Write to JSON
        with open(json_path, 'w') as json_file:
            json.dump(export_data, json_file, indent=4)
        print(f"Data exported to {json_path}")


    def displace_along_y(self, offset: float = 0):
        """
        Displace all profiles in the Y direction by a given offset.
        Parameters:
        - offset (float): The amount to displace the Y values.
        """
        self.df_original = displace_df(self.df_original, offset, 'y')
        self._reset_calculations()

        return self

    def displace_along_x(self, offset: float = 0):
        """
        Displace all profiles in the X direction by a given offset.
        Parameters:
        - offset (float): The amount to displace the X values.
        """
        self.df_original = displace_df(self.df_original, offset, 'x')
        self._reset_calculations()

        return self

    def plot(self, xlim: tuple = None, ylim: tuple = None, title: str = None, open_fig: bool = False,
             only_fit: bool = False):
        """
        Plot the selected profiles in the XY plane. The source is determined based on the last selection made.

        Parameters:
        - xlim (tuple): Limits for the x-axis.
        - ylim (tuple): Limits for the y-axis.
        - title (str): Title of the plot.
        - open_fig (bool): Whether to open the figure automatically (default False).
        - only_fit (bool): Whether to plot only the fitting curve (default False).
        """

        title = self.file_name if not title else title

        self.select() if not self.z_list_selected else None
        # Determine source from the last selection
        source = self.source_selected

        # Fallback to original if interpolated data is unavailable
        if source == "interpolated" and self.df_interpolated.empty:
            logger.info("No interpolated data found. Plotting original data.")
            source = "original"

        profiles_mapping = {
            "original": self.XY_profiles_original,
            "interpolated": self.XY_profiles_interpolated
        }

        profiles_to_plot = {z: profiles_mapping[source][z] for z in self.z_list_selected if
                            z in profiles_mapping[source]}

        title_mapping = {
            "original": f"{title} - Original data",
            "interpolated": f"{title} - Interpolated data"
        }
        title = title_mapping[source]

        if profiles_to_plot:
            plot_xy_profiles(profiles_to_plot, xlim, ylim, title, open_fig, only_fit)
        else:
            logger.info("No profiles selected. Nothing to plot.")

    def plotZY(self, xlim: tuple = None, ylim: tuple = None, title: str = "ZY profiles", open_fig: bool = False,
               only_fit: bool = False, x_list: list = None):

        if self.df_interpolated.empty:
            logger.info("Interpolated data not found. It will be performed now")
            self.interpolate()

        if x_list is None:
            x_list = [0]
        profiles_to_plot = {x: self.ZY_profiles[x] for x in x_list if x in self.ZY_profiles}
        plot_xy_profiles(profiles_to_plot, xlim, ylim, title, open_fig, only_fit, ZY=True)

    def fit_to_curve(self, open_html: bool = False, title: str = None, fix_axis: bool = False, p0: list = None, maxfev=2000, bounds=(-np.inf, np.inf)):
        """
        Fit selected profiles to a curve.

        Parameters:
        - plot (bool): Whether to plot the fitting results (default False).
        - p0 (list): Initial guess for fitting parameters.
        - maxfev (int): Maximum function evaluations (default 2000).
        - bounds (tuple): Bounds for the fitting parameters (default (-np.inf, np.inf)).
        """
        title = self.file_name if not title else None
        profiles_to_fit = {z: self.XY_profiles_interpolated[z] for z in self.z_list_selected if z in self.XY_profiles_interpolated}
        self.profiles_fitted, self.fit_results, self.fit_overview = fit_profiles_to_curve(profiles_to_fit, open_html,
                                                                                          title, fix_axis, p0, maxfev, bounds)

    def plot_fitted(self, open_html: bool = False):

        profiles_to_plot = {z: self.profiles_fitted[z] for z in self.z_list_selected if z in self.profiles_fitted}
        plot_xy_profiles(profiles_to_plot, open_html=open_html, title=self.file_name+" - Gauss fit")




class ProfilesXY:
    def __init__(self, filepath_list: list = None, json_file: str = None):
        """
        Initializes the class by reading the first 2 columns (x, y) of the provided files,
        filtering out rows where both x and y are zero, and storing the data.
        """

        self.profiles = {}
        self.fit_results_df = pd.DataFrame()  # It will store the curves fitted data when fit_to_curve is called
        self.selected_profiles = None  # Store selected profiles for method chaining
        if filepath_list:
            self.import_txt_files(filepath_list)
        if json_file:
            self.import_from_json(json_file)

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

    def fit_info(self, open_html: bool = False, only_fit: bool = True):
        """
        """
        if self.fit_results_df.empty:
            logger.warning("No curve fitting data.")
            return

        display(self.fit_results_df)
        plot_fit_results(self.fit_results_df)
        self.plot(open_html=open_html, only_fit=only_fit)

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
        """Create a new instance with the same attributes (deep copy)."""

        profilesXY_copy = self.__class__()
        # Deep copy all attributes from the current instance to the new instance
        profilesXY_copy.__dict__ = copy.deepcopy(self.__dict__)
        logger.info("Class copied")
        return profilesXY_copy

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

    def import_txt_files(self, filepath_list: list = None):
        """Internal method to load and filter data from each file. It will read the first 2 columns [x,y]"""
        if filepath_list is None:
            logger.info(f"No filepath list was given")
            return

        successful_files = 0
        for filepath in filepath_list:
            try:
                # Create full path using the directory (either custom or current)
                path = Path(filepath)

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
                logger.error(f"Error loading file {filepath}: {e}")

        print(f"Loaded {successful_files} profiles out of {len(filepath_list)} files.")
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

    def import_from_json(self, input_file='profiles.json'):
        """
        Imports profiles and fit results from a JSON file and appends them to the current profiles and fit_results_df.

        Parameters:
        - input_file (str): The name of the JSON file to import from.
        - custom_dir (str, optional): The directory where the JSON file is located. Defaults to the current working directory.
        """
        try:
            # Create a Path object for the input file
            input_path = Path(input_file)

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
        _displace_profiles(profiles_to_displace, 'x', value)
        return self

    def displace_along_y(self, value: float):
        """Displaces selected profiles or all profiles along the Y axis."""
        profiles_to_displace = self._get_profiles()
        _displace_profiles(profiles_to_displace, 'y', value)
        return self

    def plot(self, xlim: tuple = None, ylim: tuple = None, title: str = None, open_html: bool = False, only_fit=False):
        """Plots the currently selected profiles or all profiles by default."""
        profiles_to_plot = self._get_profiles()

        plot_xy_profiles(profiles_to_plot, xlim, ylim, title, open_html, only_fit)

    def rotate(self, angle=None, replace: bool = True):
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

    def fit_to_curve(self, open_html: bool = False, p0: list = None, maxfev=2000, bounds=(-np.inf, np.inf)):
        """
        """

        profiles_to_fit = self._get_profiles()
        self.profiles, self.fit_results_df, fit_overview = fit_profiles_to_curve(profiles_to_fit, open_html, None, False, p0, maxfev, bounds, XYmode= True)

        display(self.fit_results_df)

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
