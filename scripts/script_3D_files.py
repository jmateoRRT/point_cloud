import sys
import os
import logging
from IPython.display import display
from src.data_processing import ProfilesXY, DataSetXYZ

logging.getLogger().setLevel(logging.INFO)

# Get the current working directory (where the script is run) OR set a customized directory
# current_dir = os.getcwd()

filename = "SPEED_S07_V500_A45_D100.txt"
filepath = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\2024_10_10_Test_Purkersdorf\\raw_files\\"

file = filepath + filename

# 1 Initialize the dataset with a few files
dataset = DataSetXYZ(file)
dataset.plot()


dataset.filter(zlim=(-220,-100))
dataset.displace_along_y(-29.3)
dataset.rotate(-0.007)
dataset.plotZY(x_list = [-20,-15,-10])


