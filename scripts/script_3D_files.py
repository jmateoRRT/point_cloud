import logging
from src.data_processing import ProfilesXY, DataSetXYZ

logging.getLogger().setLevel(logging.INFO)

# Get the current working directory (where the script is run) OR set a customized directory
# filepath = os.getcwd()

filename = "LS_S07_V120_A45_D150_post"
filepath = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\2024_10_10_Test_Purkersdorf\\raw_files\\"

file = filepath + filename+".txt"

# 1 Initialize the dataset with a few files
dataset = DataSetXYZ(file)
# dataset.plot(title=filename)

dataset.filter(xlim=(-15,14),ylim=None,zlim=(-150,-110))
dataset.rotate(0.009)
dataset.displace_along_y(-28.85)

dataset.interpolate()

dataset.select("all").fit_to_curve()
dataset.to_json()
