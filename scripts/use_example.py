import sys
import os
import logging
# Import modules from PointCloud app
from src.data_processing import DataSet
from src.plotting_functions import plot_xy_profiles, plot_zy_profiles, plot_2D_files
logging.getLogger().setLevel(logging.INFO)


# 1. Manage data set instances from wenglor 3D raw data

"""Write here your settings"""
dirname = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\raw\\Test_07.08"
filename1 = "point_cloud.txt"

# Initialize DataSet instances
data_set1 = DataSet(filename=filename1, dirname=dirname)

# Plot an XY profile at a specific Z coordinate
plot_xy_profiles(data_set1, 0.4)
# Plot a ZY profile at a specific X coordinate
plot_zy_profiles(data_set1, x_coord=0)
