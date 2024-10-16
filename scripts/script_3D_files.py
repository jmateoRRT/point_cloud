import sys
import os
import logging
# Import modules from PointCloud app
from src.data_processing import DataSetXYZ, ProfilesXY
from src.helper_plotting import plot_xy_profiles, plot_zy_profiles
logging.getLogger().setLevel(logging.INFO)

"""Place the .txt files in the same folder as this script or edit dirname"""
# dirname = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\raw\\Test_07.08\\"
dirname = ""
filename = "data.txt"
filepath = dirname+filename

# 1. Initialize DataSet instances
data_set1 = DataSetXYZ(filepath, column_names=['x', 'z', 'y', 'scalar'])

# 2. Plot 2D and 3D profiles
# data_set1.plot_XYZ(z_coords=range(0, 35, 5))

z_coords = [20]
plot = True
p0 = [1,1,1]  # Default guesses: [amplitude, mu, sigma]
# data_set1.plot_XY(z_coords)
data_set1.fit_profiles_to_curve(z_coords, plot, p0)

"""
# Extract df
df = data_set1.extract_XY_to_df(15)


# 3.1 create Porfile class
profiles = ProfilesXY()

profiles.append_df(df, "coord_15")
profiles.plot()
"""