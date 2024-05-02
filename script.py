from file_operations import FileFiltering
from plotting import Plotter
from data_processor import DataProcessor

"""User inputs"""
filename = "data.txt"
indices = "4,7,15,52,63,90,120,140"



data = DataProcessor.txt_to_dict(filename)
indices = indices.split(",")
indices = [int(value.strip()) for value in indices]

Plotter.plot_3d(data,indices)
Plotter.plot_2d(data,indices)