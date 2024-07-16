from plotter import Plotter
from data_processing import DataSet, FileFiltering
import logging
# Set logging level to WARNING to suppress debug messages from matplotlib
logging.getLogger().setLevel(logging.INFO)

"""Write here your settings or leave it blank and use default settings in settings.py"""
dirname = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\raw\\Sample0"
filename = "data.txt"
column_names = ['x', 'z', 'y']


# Initialize DataSet instance
data_set1 = DataSet(filename="data.txt")


# Plot profiles for a single z coordinate
Plotter.plot_2d([data_set1], 12.0)

# Plot profiles for multiple z coordinates
Plotter.plot_2d([data_set1], [10.0, 20.0, 30.0])








