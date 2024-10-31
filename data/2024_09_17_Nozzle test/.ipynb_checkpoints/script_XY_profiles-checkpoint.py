import logging

# Import modules from PointCloud app
from data_processing import ProfilesXY

logging.getLogger().setLevel(logging.INFO)

"""Place the .txt files in the same folder as this script or edit dirname"""
dirname = ""
file1 = "2D_sample1.txt"
files = [file1]


# 1 Initialize the dataset with a few files (*files)
profiles = ProfilesXY(*files)

# 2 Filter the profiles by x and y limits
# profiles.filter_profiles_by_limits(x_limits=None, y_limits=None)

# 3 Plot profiles
profiles.plot()

# 4 Calculate areas and plot with a horizontal line at y = 10
profiles.horizontal_line(y_value=121)

# 5 Calculate curve fit
# 5.1 It helps to provide custom initial guesses and bounds
p0 = [11, 17.0, 10.0]  # Guesses for amplitude, mu, and sigma
# bounds = ([0, 0, 0], [10, 100, 50])  # Positive amplitude and sigma, and some reasonable bounds

# 5.2 Plot fit
profiles.fit_to_curve(p0=p0, maxfev=5000)




# 6 Append more profiles if needed
# dataset.append_profiles()
