from plotting import DataProcessor, Plotter
from file_operations import FileFiltering

filename = "data.txt"

data = DataProcessor.txt_to_dict(filename)
user_input = "4,7,15,52,63,90,120,140"
user_input = user_input.split(",")
indices = [int(value.strip()) for value in user_input]

Plotter.plot_3d(data,indices)