import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np


def plot_xy_profiles(profiles: dict, xlim: tuple = None, ylim: tuple = None):
    plt.figure(figsize=(10, 6))

    names = profiles.keys()
    for name in names:
        df = profiles[name]
        plt.plot(df['x'], df['y'], label=name)

    plt.xlabel('X')
    plt.ylabel('Y')
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.title('2D Profiles')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_zy_profiles(*args, tolerance_x_axis=0, save_path=None):
    # TODO this function must plot ZY profiles
    pass


