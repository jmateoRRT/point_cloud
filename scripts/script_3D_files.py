import sys
import os
import logging
# Import modules from PointCloud app
from src.data_processing import DataSet
from src.plotting_functions import plot_xy_profiles, plot_zy_profiles
logging.getLogger().setLevel(logging.INFO)

"""Place the .txt files in the same folder as this script or edit dirname"""
# dirname = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\raw\\Test_07.08\\"
dirname = ""
filename = "data.txt"
filepath = dirname+filename

# 1. Initialize DataSet instances
data_set1 = DataSet(filepath, column_names=['x', 'z', 'y', 'scalar'])

# 2. Plot 2D and 3D profiles
data_set1.extract_XY_profiles(save_txt=False)
data_set1.extract_XYZ_profiles(z_coords=range(0, 35, 5), save_txt=True)

