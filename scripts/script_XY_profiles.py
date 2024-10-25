import sys
import os
import logging
from IPython.display import display
from src.data_processing import ProfilesXY
logging.getLogger().setLevel(logging.WARNING)

# Get the current working directory (where the script is run) OR set a customized directory
# current_dir = os.getcwd()
custom_dir = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\2024_09_17_Nozzle test\\Cleaning result\\"

# List all .txt files in the current OR custom dir
files = [f for f in os.listdir(custom_dir) if f.endswith('.txt')]

for index, item in enumerate(files):
    print(f"{index}: {item}")



# 1 Initialize the dataset with a few files (*files)
# Initialize the class with json file
profiles = ProfilesXY(json_file = "All profiles_filtered.json", custom_dir=custom_dir)

# 2 Filter the profiles by x and y limits
# profiles.filter_profiles_by_limits(x_limits=None, y_limits=None)

# 3 Plot profiles
# rofiles.plot()

# 4 Calculate areas and plot with a horizontal line at y = 10
# profiles.horizontal_line(y_value=10.9)

# 5 Calculate curve fit
# 5.1 It helps to provide custom initial guesses and bounds
# p0 = [11, 17.0, 10.0]  # Guesses for amplitude, mu, and sigma
# bounds = ([0, 0, 0], [10, 100, 50])  # Positive amplitude and sigma, and some reasonable bounds

# 5.2 Plot fit




# 6 Append more profiles if needed
# dataset.append_profiles()
