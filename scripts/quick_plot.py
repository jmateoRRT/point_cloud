from data_processing import DataProcessor
from plotting import Plotter


"""Write here your desired arguments"""
filename = "../data.txt"
indices = "4,7,15,52,63,90,120,140"

indices = [int(i) for i in indices.split(',')]

# Initialize classes
data_processor = DataProcessor(filename)
plotter = Plotter()

# Plot 2D
plotter.plot_2d(data_processor.data, indices)

# Plot 3D
plotter.plot_3d(data_processor.data, indices)



