import logging

import numpy as np
from matplotlib import pyplot as plt

# Import modules from PointCloud app
from data_processing import ProfilesXY
from helper_functions import gauss_function

x_data = np.linspace(0, 100, 1000)
p0 = [11, 50, 10.0]  # amplitude, mu, and sigma

initial_curve = gauss_function(x_data, *p0)
plt.plot(x_data, initial_curve, '--', label='Initial Guess')
plt.show()
