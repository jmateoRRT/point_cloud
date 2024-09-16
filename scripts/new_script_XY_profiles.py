import matplotlib.pyplot as plt
import logging

# Import modules from PointCloud app
from src.plotting_functions import plot_xy_profiles, plot_zy_profiles, plot_2D_files
from data_processing import ProfilesXY

logging.getLogger().setLevel(logging.INFO)

"""Place the .txt files in the same folder as this script or edit dirname"""
dirname = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\raw\\Profiles_2022\\2D extracts\\"
file1 = "sample1_2D_profile_Zcoord=91.87.txt"
file2 = "sample1_2D_profile_Zcoord=93.87.txt"
files = [dirname + file1, dirname + file2]

# Initialize the dataset with a few files
dataset = ProfilesXY(*files)

# Append more profiles if needed
# dataset.append_profiles()

# Filter the profiles by x and y limits
dataset.filter_by_limits(x_limits=(16, 18), y_limits=None)

# Plot profiles
dataset.plot_profiles()

# Calculate areas and plot with a horizontal line at y = 10
dataset.calculate_area_and_plot(y_value=10.88)
