import logging
from src.data_processing import ProfilesXY, DataSetXYZ, Compare

logging.getLogger().setLevel(logging.INFO)

# Get the current working directory (where the script is run) OR set a customized directory
# filepath = os.getcwd()

filename = "LS_S07_V120_A45_D050_post"
filename_pre = "LS_S07_V120_A45_D050_pre"
filepath = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\2024_10_10_Test_Purkersdorf\\data\\Test10.12\\"



# Initialize the Compare class
compare = Compare()

# Load multiple JSON files
compare.load_json(filepath+"N2(0)_S07_V500_A45_D100.json")
compare.load_json(filepath+"N2(+3)_S07_V500_A45_D100.json")
compare.load_json(filepath+"N2(+6)_S07_V500_A45_D100.json")

compare.plot_box_plots()
