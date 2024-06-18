# src/main.py
import settings
from src.data_processing import DataSet
from src.plotter import Plotter


def main():
    # Initialize DataSet instances
    data1 = DataSet(filename="data_downsampled_factor2.txt")
    data2 = DataSet(filename="data_downsampled_factor10.txt")

    # Get indices from user
    indices = settings.indices

    # Initialize the Plotter with DataSet instances
    plotter = Plotter(data1, data2)

    # Plotting 2D profiles for selected z values
    plotter.plot_2d(indices)

    # Plotting 3D profiles for selected z values
    plotter.plot_3d(indices)


if __name__ == "__main__":
    main()
