import data_processing
import plotting
import file_operations

def main():
    print("What do you want to do?:")
    print("1. Downsampling: To filter the data set by reducing its lines (.txt)")
    print("2. Plot 2D profiles")
    print("3. Plot 3D profiles")
    choice = input("Enter your choice (1, 2 or 3): ")

    if choice == "1":
        input_file = input("Type filename of input data set [press enter for default]")
        if not input_file:
            input_file = "../data/raw/data.txt"
        print(f"{input_file} taken")

        factor = float(input("Type a factor of downsampling. [Press enter for default]"))
        if not factor:
            factor = 10
        print(f"factor {factor} taken")

        output_file = input("Type the name of the output file. [Press enter for default]")
        if output_file:
            output_file = output_file + ".txt"
        else:
            output_file = f"data_filtered_factor{int(factor)}.txt"  # Dynamically construct output file name
        print(f"{output_file} taken")

        file_operations.downsampling(input_file, output_file, factor)


    elif choice == "2":
        # Plot 2D Profiles
        filename = "../data/filtered/data_filtered_factor10.txt"
        data = data_processing.read_points(filename)
        indices = [10, 50, 70]  # Indices of z values to plot

        print(f"You can choose indices from 0 to {len(data)}. You chose {indices}")

        plotting.plot_2d(data, indices)

    elif choice == "3":
        # Plot 3D Profiles
        filename = "../data/filtered/data_filtered_factor10.txt"
        data = data_processing.read_points(filename)
        indices = [20, 80, 90]  # Indices of z values to plot

        print(f"You can choose indices from 0 to {len(data)}. You chose {indices}")

        plotting.plot_3d(data, indices)

    else:
        print("Invalid choice. Please enter 1, 2 or 3.")


if __name__ == "__main__":
    main()
