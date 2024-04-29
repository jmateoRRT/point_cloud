from plotting import DataProcessor, Plotter
from file_operations import FileFiltering

filename = "data.txt"

data = DataProcessor.txt_to_dict(filename)
indices = list(range(1, 51))

Plotter.plot_3d(data,indices)