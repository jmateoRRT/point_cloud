import settings
from plotter import Plotter
from data_processing import DataSet, FileFiltering
import logging
# Set logging level to WARNING to suppress debug messages from matplotlib
logging.getLogger().setLevel(logging.INFO)


def main():
    # Initialize DataSet instances
    data_set1 = DataSet()

    # Downsize by intervals and get a new DataSet instance
    # filtered_data_set = FileFiltering.downsize_by_intervals(data_set1, axle='z', interval=10.0)

    # The filtered data is now available in filtered_data_set

    # Plot profiles for a single z coordinate from both datasets
    # Plotter.plot_2d([data_set1], 12.0)

    # Plot profiles for multiple z coordinates
    Plotter.plot_2d([data_set1])

if __name__ == "__main__":
    main()
