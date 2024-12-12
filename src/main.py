import logging
from src.data_processing import ProfilesXY, DataSetXYZ

logging.getLogger().setLevel(logging.INFO)

# Get the current working directory (where the script is run) OR set a customized directory
# filepath = os.getcwd()

filename = "LS_S07_V120_A45_D050_post"
filename_pre = "LS_S07_V120_A45_D050_pre"
filepath = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\2024_10_10_Test_Purkersdorf\\data\\txt_raw_files\\"

file = filepath + filename+".txt"
file_pre = filepath + filename_pre+".txt"

# 1 Initialize the dataset with a few files
dataset = DataSetXYZ(file)
# dataset.load_pre(file_pre)
# dataset.plot(title=filename)

# Filter Z and Plot
dataset.plot_3d()
dataset.filter(xlim= (-10,15),zlim = (-170, -70))
#dataset.align(-4)
dataset.select(20,z_range=(-120,-110)).plot(ylim=(27,30))
dataset.interpolate()



dataset.filter(xlim=(-15,14),ylim=None,zlim=(-150,-110))
dataset.rotate(0.009)
dataset.displace_along_y(-28.85)

dataset.interpolate()

dataset.select().fit_to_curve()
