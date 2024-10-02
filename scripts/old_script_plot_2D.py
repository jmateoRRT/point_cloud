import matplotlib.pyplot as plt
import logging

# Import modules from PointCloud app
from src.plotting_functions import plot_xy_profiles, plot_zy_profiles, plot_2D_files
logging.getLogger().setLevel(logging.INFO)

"""Place the .txt files in the same folder as this script or edit dirname"""
dirname = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\raw\\2D_files\\"
file1 = "2D_sample1.txt"
file2 = "2D_sample2.txt"


files = [dirname+file1, dirname+file2]

ax, areas = plot_2D_files(files)
plt.show()
print(areas)