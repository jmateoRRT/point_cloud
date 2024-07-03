import settings
from plotter import Plotter
from data_processing import DataSet
import logging
# Set logging level to WARNING to suppress debug messages from matplotlib
logging.getLogger().setLevel(logging.INFO)


def main():
    # Initialize DataSet instances
    data_set1 = DataSet(filename="data.txt")
    data_set2 = DataSet(filename="data.txt")

    # Plot profiles for a single z coordinate from both datasets
    Plotter.plot_2d([data_set1], 12.0)

    # Plot profiles for multiple z coordinates
    Plotter.plot_2d([data_set1], [10.0, 20.0, 30.0])

if __name__ == "__main__":
    main()
