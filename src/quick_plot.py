from data_processing import DataProcessor
from plotting import Plotter


# Write here your desired arguments:
filename = "../data.txt"
indices = "4,7,15,52,63,90,120,140"

indices = [int(i) for i in indices.split(',')]

# Process the data
data_processor = DataProcessor(filename)

# Initialize the plotter
plotter = Plotter()

# Plot 2D
print(f"Plotting 2D profiles for indices: {indices}")
plotter.plot_2d(data_processor.data, indices)

# Plot 3D
print(f"Plotting 3D profiles for indices: {indices}")
plotter.plot_3d(data_processor.data, indices)



