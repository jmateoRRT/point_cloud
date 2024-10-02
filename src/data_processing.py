import pandas as pd
import json

from plotting_functions import plot_xy_profiles
from src import logger
from scipy.optimize import curve_fit
import numpy as np

from src.helper_functions import gauss_function, _displace_helper, _apply_rotation
import matplotlib.pyplot as plt
from pathlib import Path

from IPython.display import display


class DataSet:
    """
    A class to handle operations for analyzing point cloud 3D data.
    This class provides functionality to read a dataset from a file, generate profile information
    based on x and z coordinates, and find the closest coordinate values for analysis.
    """

    def __init__(self, filepath: str = "data.txt", column_names: list = ['x', 'z', 'y', 'scalar']):
        """
        Initialize the DataSet instance and load the data.
        """
        logger.info("Initializing DataSet class...")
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

        self.profiles_info = self._generate_profiles_info()
        print(self.__repr__())

    def __repr__(self):
        """
        Provide a string representation of the DataSet instance, summarizing profile information.
        """
        return (f'"{self.filename}" contains '
                f"{self.profiles_info[0]} XY profiles along the Z coordinate. The range is {self.profiles_info[1]}")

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

        return [unique_values_z_axis, range_z]

    def _get_closest_z_value(self, z_coord: float) -> float:
        """
        Find the closest Z value less than or equal to the given coordinate.
        """
        unique_values = sorted(self.df["z"].unique(), reverse=True)
        for val in unique_values:
            if val <= z_coord:
                return val

    def _filter_by_range(self, df: pd.DataFrame, x_range: tuple = None, y_range: tuple = None) -> pd.DataFrame:
        """
        Helper function to filter a dataframe by given x and y ranges.
        """
        if x_range:
            df = df[(df['x'] >= x_range[0]) & (df['x'] <= x_range[1])]
        if y_range:
            df = df[(df['y'] >= y_range[0]) & (df['y'] <= y_range[1])]
        return df

    def plot_XY_profiles(self, z_coords: tuple, xlim: tuple = None, ylim: tuple = None):
        # TODO simply plot in a XY graph the selected coordinates
        profiles = {}

        for z in z_coords:
            z = self._get_closest_z_value(z)
            profiles[z] = self.extract_XY_profile_to_df(z)

        plot_xy_profiles(profiles, xlim, ylim)

    def extract_XY_profile_to_df(self, z_coord=0, save_txt=False, x_range=None, y_range=None):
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
            df_filtered = self._filter_by_range(df_filtered, x_range, y_range)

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

    def plot_XYZ_profiles(self, z_coords, save_txt=False, x_range=None, y_range=None):
        """
        Extract XYZ profiles at specified Z coordinates, plot them in 3D, and optionally save to .txt files.

        Parameters:
            z_coords (list): List of Z coordinates for which to extract XY profiles.
            save_txt (bool): If True, save the XYZ profiles to .txt files.
            x_range (tuple): Optional tuple specifying the (min, max) x range to filter.
            y_range (tuple): Optional tuple specifying the (min, max) y range to filter.
        """
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        all_data = []  # To store all (X, Z, Y) values for saving to file

        for z in z_coords:
            z = self._get_closest_z_value(z)
            df_filtered = self.df[self.df['z'] == z]

            if df_filtered.empty:
                print(f"No data found for Z={z}")
                continue

            # Apply filtering based on x_range and y_range
            df_filtered = self._filter_by_range(df_filtered, x_range, y_range)

            # Extract X, Y, Z values
            x_values = df_filtered['x'].values
            y_values = df_filtered['y'].values
            z_values = [z] * len(x_values)  # Constant Z value for the current profile

            # Append the data for saving
            all_data.extend(zip(x_values, z_values, y_values))

            # Plot the profile in 3D
            ax.plot(x_values, y_values, z_values, label=f"Z={z}")

            # Optionally save the profiles
            if save_txt:
                filename = f"{Path(self.filepath).stem}_filtered.txt"
                with open(filename, 'w') as f:
                    for x, z, y in all_data:
                        f.write(f"{x:.4f}   {z:.4f}   {y:.4f}\n")
                print(f"Saved XY profile belonging to Z = {z} to {filename}")

        # Plot configuration
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('3D XYZ Profiles at certain Z Coordinates')
        ax.legend()
        ax.grid(True)

        plt.show()

        return ax


class ProfilesXY:
    def __init__(self, filenames: list = None):
        """
        Initializes the class by reading the first 2 columns (x, y) of the provided files,
        filtering out rows where both x and y are zero, and storing the data.
        """
        self.profiles = {}
        self._load_files(filenames)

    def _load_files(self, filenames: list = None):
        """Internal method to load and filter data from each file."""
        if filenames is None:
            logger.info(f"No filenames were given")

        successful_files = 0
        for filename in filenames:
            try:
                path = Path(filename)

                # Strip extension to get the profile name
                name = path.stem

                if not path.exists():
                    logger.warning(f"File not found: {name}")
                    continue

                # Load the data into a DataFrame
                logger.info(f'Reading data from "{name}"...')
                df = pd.read_csv(path, sep=r'\s+', header=None, names=['x', 'y'], index_col=False)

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

        logger.info(f"Loaded {successful_files} profiles out of {len(filenames)} files.")
        self.profiles_info()

    def profiles_info(self):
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

    def profiles_list(self):
        profiles_list = []
        for name in self.profiles.keys():
            profiles_list.append(name)
        return profiles_list

    def append_profiles_from_files(self, filenames: list):
        """
        Appends more profiles from the given filenames. If the name is already in use, it will be overwritten.
        """
        logger.info("Appending more profiles...")
        self._load_files(filenames)

    def append_profile_from_df(self, df, name: str):
        """
        Appends more profiles from the given df. If the name is already in use, it will be overwritten.
        """
        logger.info("Appending profile...")

        # Filter rows where both x and y are 0.0
        logger.info(f'Removing zero rows')
        df_filtered = df[(df['x'] != 0.0) | (df['y'] != 0.0)]

        if df_filtered.empty:
            logger.warning(f"Data frame has empty data after filtering.")
        if self.profiles[name]:
            logger.warning(f'Profile name "{name}" already in use, it will be overridden')
        self.profiles[name] = df_filtered

    def remove_profiles(self, selected_names: list = None):
        """
        Removes the selected profiles from self.profiles. If profile_names is None, it will delete all profiles.

        Parameters:
        - profile_names: List of profiles to remove. If None, all profiles will be deleted.
        """
        if selected_names is None:
            logger.info("Deleting all profiles...")
            self.profiles.clear()
        else:
            for profile in selected_names:
                if profile in self.profiles:
                    del self.profiles[profile]
                    logger.info(f"Profile {profile} deleted.")
                else:
                    logger.warning(f"Profile {profile} not found for deletion.")

    def export_profiles_to_json(self, output_file='profiles.json', selected_names: list = None):
        """
        Exports the selected profiles to a JSON file. If profile_names is None, all profiles are exported.

        Parameters:
        - output_file: Name of the JSON file to export to. Default is 'profiles.json'.
        - profile_names: List of profiles to export. If None, all profiles are exported.
        """
        try:
            if selected_names is None:
                profiles_to_export = self.profiles
            else:
                profiles_to_export = {name: self.profiles[name] for name in selected_names if name in self.profiles}

            profiles_dict = {name: df.to_dict(orient='list') for name, df in profiles_to_export.items()}
            with open(output_file, 'w') as f:
                json.dump(profiles_dict, f, indent=4)

            logger.info(f"Profiles successfully exported to {output_file}.")
        except Exception as e:
            logger.error(f"Error exporting profiles to JSON: {e}")

    def displace_profiles_along_x(self, value: float, selected_names: list = None):
        """
        Displaces the selected profiles along the X axis by the desired amount.

        Parameters:
        - value: Amount to displace the profiles by.
        - selected_names: List of profiles to displace. If None, all profiles will be displaced.
        """
        _displace_helper(self.profiles, 'x', value, selected_names)

    def displace_profiles_along_y(self, value: float, selected_names: list = None):
        """
        Displaces the selected profiles along the Y axis by the desired amount.

        Parameters:
        - value: Amount to displace the profiles by.
        - selected_names: List of profiles to displace. If None, all profiles will be displaced.
        """
        # TODO change the method so it parses the specific df to the helper, not the whole dict
        _displace_helper(self.profiles, 'y', value, selected_names)

    def plot_profiles(self, selected_names: list = None, xlim: tuple = None, ylim: tuple = None):
        """
        Plots all the profiles or only selected profiles.

        Parameters:
        - profile_names: List of filenames to plot. If None, all profiles are plotted.
        """
        if selected_names is None:
            selected_names = self.profiles.keys()

        profiles = {}

        for name in selected_names:
            if name in self.profiles:
                profiles[name] = self.profiles[name]
            else:
                logger.warning(f"Profile {name} not found.")

        plot_xy_profiles(profiles, xlim, ylim)

    def rotate_profiles(self, angle=None, selected_names: list = None):
        """
        Rotates the selected profiles by the specified angle. If no angle is provided,
        a warning will be logged. Rotation will be applied to both 'x' and 'y' values.

        Parameters:
        - angle: The angle in degrees to rotate the profiles by.
        - selected_names: List of profile names to rotate. If None, all profiles will be rotated.
        """
        if angle is None:
            logger.warning("No angle provided for rotation.")
            return

        if selected_names is None:
            selected_names = self.profiles.keys()

        for profile in selected_names:
            if profile in self.profiles:
                df = self.profiles[profile]

                # Apply rotation
                rotated_df = _apply_rotation(df, angle)

                # Replace the original profile with the rotated one
                self.profiles[profile] = rotated_df

                logger.info(f"Profile {profile} rotated by {angle} degrees.")
            else:
                logger.warning(f"Profile {profile} not found.")

    def filter_profiles(self, x_limits=None, y_limits=None, minus=False, selected_names: list = None):
        """
        Filters the profiles based on x and y limits. This will override the current profiles and data out of the
        filter limits will be lost

        Parameters:
        - x_limits: Tuple (x_min, x_max) to filter x values. None means no filtering.
        - y_limits: Tuple (y_min, y_max) to filter y values. None means no filtering.
        - selected_profiles: List of filenames to filter. If None, all profiles are filtered.
        """
        if selected_names is None:
            selected_names = self.profiles.keys()

        for filename in selected_names:
            if filename in self.profiles:
                df = self.profiles[filename]

                # Apply x limits
                if x_limits is not None:
                    x_min, x_max = x_limits
                    df = df[(df['x'] >= x_min) & (df['x'] <= x_max)]

                # Apply y limits
                if y_limits is not None:
                    y_min, y_max = y_limits
                    df = df[(df['y'] >= y_min) & (df['y'] <= y_max)]

                # Apply minus
                if minus:
                    df['y'] = -1 * df['y']

                self.profiles[filename] = df
                logger.info(f"Profile {filename} was filtered using specified limits.")

            else:
                logger.warning(f"Profile {filename} not found for filtering.")

        self.profiles_info()

    def curve_fit(self, selected_names: list = None, p0: list = None, maxfev=2000, bounds=(-np.inf, np.inf)):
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
        if selected_names is None:
            selected_names = self.profiles.keys()

        fit_results = []
        plt.figure(figsize=(10, 6))

        for profile in selected_names:
            if profile in self.profiles:
                df = self.profiles[profile]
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
                    fit_results.append((profile, a, mu, sigma))

                    # Plot original and fitted data
                    plt.plot(x_data, y_data, label=f"{profile} (original)")
                    plt.plot(x_data, gauss_function(x_data, *popt), '--', label=f"{profile} (fit)")

                except RuntimeError as e:
                    logger.error(f"Curve fitting failed for {profile}: {e}")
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

    def horizontal_line(self, y_value, selected_names: list = None, xlim: tuple = None, ylim: tuple = None):
        """
        Plots a horizontal line at the given Y coordinate and calculates the areas
        above and below that line for each profile. The results are printed in a table.

        Parameters:
        - y_value: The Y coordinate at which to plot the horizontal line.
        - selected_profiles: List of profiles to calculate. If None, all profiles are considered.
        """
        if selected_names is None:
            selected_names = self.profiles.keys()

        area_data = []
        plt.figure(figsize=(10, 6))
        for filename in selected_names:
            if filename in self.profiles:
                df = self.profiles[filename]

                # Plot profile
                plt.plot(df['x'], df['y'], label=filename)

                # Calculate areas above and below the line
                area_above = ((df['y'] - y_value)[df['y'] > y_value]).sum()
                area_below = ((y_value - df['y'])[df['y'] < y_value]).sum()

                # Store results
                area_data.append((filename, area_above, area_below))
            else:
                logger.warning(f"Profile {filename} not found.")

        # Display area results in a DataFrame
        df_areas = pd.DataFrame(area_data, columns=['Profile', 'Area Above', 'Area Below'])
        print("\nArea Calculation Results:")
        display(df_areas)

        # Plot the horizontal line
        plt.axhline(y=y_value, color='red', linestyle='--', label=f'y={y_value}')
        plt.xlim(xlim)
        plt.ylim(ylim)
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title(f'2D Profiles and Horizontal Line at y={y_value}')
        plt.legend()
        plt.grid(True)
        plt.show()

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
