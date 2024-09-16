import pandas as pd
from src import logger
from src.helper_functions import find_closest_value
import matplotlib.pyplot as plt
from pathlib import Path
import plotly.graph_objects as go
import plotly.io as pio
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

    def extract_XY_profiles(self, z_coords=[0], save_txt=False, x_range=None, y_range=None):
        """
        Extract XY profiles at specified Z coordinates, plot them, and optionally save to .txt files.

        Parameters:
            z_coords (list): List of Z coordinates for which to extract XY profiles.
            save_txt (bool): If True, save the XY profiles to .txt files.
            x_range (tuple): Optional tuple specifying the (min, max) x range to filter.
            y_range (tuple): Optional tuple specifying the (min, max) y range to filter.
        """
        plt.figure(figsize=(8, 6))

        for z in z_coords:
            z = self._get_closest_z_value(z)
            df_filtered = self.df[self.df['z'] == z]

            if df_filtered.empty:
                print(f"No data found for Z={z}")
                continue

            # Apply filtering based on x_range and y_range
            df_filtered = self._filter_by_range(df_filtered, x_range, y_range)

            x_values = df_filtered['x'].values
            y_values = df_filtered['y'].values

            # Plot the profile
            plt.plot(x_values, y_values, label=f"Z={z}")

            # Optionally save to .txt
            if save_txt:
                filename = f"{Path(self.filepath).stem}_2D_profile_Zcoord={z}.txt"
                with open(filename, 'w') as f:
                    for x, y in zip(x_values, y_values):
                        f.write(f"{x}   {y}\n")
                print(f"Saved profile to {filename}")

        # Configure plot settings
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('XY Profiles at certain Z Coordinates')
        plt.legend()
        plt.grid(True)
        plt.show()

        ax = plt.gca()

        return ax

    def extract_XYZ_profiles(self, z_coords, save_txt=False, x_range=None, y_range=None):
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

    def curve_fit(self):
        # TODO
        pass


class ProfilesXY:
    def __init__(self, *filenames):
        """
        Initializes the class by reading the first 2 columns (x, y) of the provided .txt files,
        filtering out rows where both x and y are zero, and storing the data.
        """
        self.profiles = {}
        self._load_files(filenames)
        self._show_profile_info()

    def _load_files(self, filenames):
        """Internal method to load and filter data from each file."""
        successful_files = 0
        for filename in filenames:
            try:
                # Convert the filename to a Path object
                path = Path(filename)
                name = path.name

                # Check if the file exists using pathlib
                if not path.exists():
                    logger.warning(f"File not found: {name}")
                    continue

                # Load the data into a DataFrame
                logger.info(f'Reading data from "{name}"...')
                df = pd.read_csv(path, sep=r'\s+', header=None, names=['x', 'y'])

                # Filter rows where both x and y are 0.0
                df_filtered = df[(df['x'] != 0.0) | (df['y'] != 0.0)]

                if df_filtered.empty:
                    logger.warning(f"File {name} has no valid data after filtering.")
                    continue

                self.profiles[name] = df_filtered
                successful_files += 1
            except Exception as e:
                logger.error(f"Error loading file {filename}: {e}")

        logger.info(f"Loaded {successful_files} profiles out of {len(filenames)} files.")
        self._show_profile_info()

    def append_profiles(self, *filenames):
        """
        Appends more profiles from the given filenames.
        """
        logger.info("Appending more profiles...")
        self._load_files(filenames)
        self._show_profile_info()

    def _show_profile_info(self):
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

        # Use a DataFrame to show the profile information
        df_info = pd.DataFrame(profile_data, columns=['Profile', 'Points', 'X Min', 'X Max'])

        # Print the table for Jupyter-friendly output
        print("\nProfile Information:")
        display(df_info)

    def plot_profiles(self, selected_profiles=None):
        """
        Plots all the profiles or only selected profiles.

        Parameters:
        - selected_profiles: List of filenames to plot. If None, all profiles are plotted.
        """
        if selected_profiles is None:
            selected_profiles = self.profiles.keys()

        plt.figure(figsize=(10, 6))
        for filename in selected_profiles:
            if filename in self.profiles:
                df = self.profiles[filename]
                plt.plot(df['x'], df['y'], label=filename)
            else:
                logger.warning(f"Profile {filename} not found.")

        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('2D Profiles')
        plt.legend()
        plt.grid(True)
        plt.show()

    def filter_by_limits(self, x_limits=None, y_limits=None, selected_profiles=None):
        """
        Filters the profiles based on x and y limits.

        Parameters:
        - x_limits: Tuple (x_min, x_max) to filter x values. None means no filtering.
        - y_limits: Tuple (y_min, y_max) to filter y values. None means no filtering.
        - selected_profiles: List of filenames to filter. If None, all profiles are filtered.
        """
        if selected_profiles is None:
            selected_profiles = self.profiles.keys()

        for filename in selected_profiles:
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

                self.profiles[filename] = df
                logger.info(f"Profile {filename} was filtered using specified limits.")

            else:
                logger.warning(f"Profile {filename} not found for filtering.")

        self._show_profile_info()

    def calculate_area_and_plot(self, y_value, selected_profiles=None):
        """
        Plots a horizontal line at the given Y coordinate and calculates the areas
        above and below that line for each profile. The results are printed in a table.

        Parameters:
        - y_value: The Y coordinate at which to plot the horizontal line.
        - selected_profiles: List of profiles to calculate. If None, all profiles are considered.
        """
        if selected_profiles is None:
            selected_profiles = self.profiles.keys()

        area_data = []
        plt.figure(figsize=(10, 6))
        for filename in selected_profiles:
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
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title(f'2D Profiles and Horizontal Line at y={y_value}')
        plt.legend()
        plt.grid(True)
        plt.show()

