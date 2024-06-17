from data_processing import DataProcessor
from plotting import Plotter


"""Write here your settings or leave it blank and use default settings in settings.py"""
dirname = "C:\\Users\\mateo.javier\\PycharmProjects\\Point_cloud_app\\data\\raw\\Sample0"
filename = "data.txt"
column_names = ['x', 'z', 'y']
indices = "4,7,15,52,63,90,120,140"

indices = [int(i) for i in indices.split(',')]

# Initialize classes
data_processor = DataProcessor(dirname, filename, column_names)
plotter = Plotter()

# Plot 2D
plotter.plot_2d(data_processor.data, indices)

# Plot 3D
plotter.plot_3d(data_processor.data, indices)



