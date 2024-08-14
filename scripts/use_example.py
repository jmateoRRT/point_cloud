# Import necessary libraries
from src.data_processing import DataSet
from src.plotting import plot_xy_profile, plot_zy_profile

import logging
logging.getLogger().setLevel(logging.ERROR)

"""Write here your settings or leave it to None and use default settings in settings.py"""
dirname = "C:\\Users\\mateo.javier\\Desktop\\Test 07.08"
filename1 = "2024_08_07_563mm.txt"
column_names = ['x', 'z', 'y', 'scalar']

# Initialize DataSet instances
data_set1 = DataSet(filename=filename1, dirname=dirname, column_names=column_names)

# Plot an XY profile at a specific Z coordinate
plot_xy_profile(data_set1, z_coord=0.4)

# Plot a ZY profile at a specific X coordinate
plot_zy_profile(data_set1, x_coord=0)
