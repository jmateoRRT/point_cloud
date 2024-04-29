import os
from plotting import Plotter
from operations import FileOperations


def main():
    """
    The user must write here default selections or type them accordingly in the command line
    """
    # File operations
    default_input_file_name = "data.txt"
    default_input_file_path = "data/raw/"

    print("What do you want to do?:")
    print("1. Edit .txt files\n"
          "2. Plot graphs")

    choice = input("Enter your choice (1, 2): ")

    if choice == "1":  # EDIT .TXT FILES

        filename = input_filename(default_input_file_name, default_input_file_path)

        choice = input(f"What do you want to do with {filename}?\n"
                       "1. Downsample by a factor of X\n"
                       "2. Trim\n"
                       "3. Extract a 2D profile\n")

        if choice == "1":  # DOWNSAMPLE
            factor = input("Type a factor of txt_downsampling. [Press enter for default] ")
            if not factor:
                factor = None

            FileOperations.txt_downsampling(filename, None, factor)

        if choice == 2:
            # TODO: Write code here
            pass
        elif choice == 3:
            # TODO: Write code here
            pass


    elif choice == "2":  # Plot profiles
        filename = input_filename(default_input_file_name, default_input_file_path)

        data = FileOperations().txt_to_dict(filename)
        indices = [10, 50, 70]  # Indices of z values to plot
        # TODO choose index
        print(f"You can choose indices from 0 to {len(data)}. You chose {indices}")

        Plotter().plot_2d(data, indices)

    elif choice == "3":
        #  TODO write code here
        # Plot 3D Profiles
        filename = "../data/filtered/data_filtered_factor10.txt"
        data = FileOperations().txt_to_dict(filename)
        indices = [20, 80, 90]  # Indices of z values to plot

        print(f"You can choose indices from 0 to {len(data)}. You chose {indices}")
        Plotter().plot_3d(data, indices)

    else:
        print("Invalid choice. Please enter 1, 2 or 3.")


def input_filename(default_input_file_name, default_input_file_path):
    """ This function asks the user a file name to work with"""

    print(f'This script can manage .txt files from "{default_input_file_path}"')
    input_file_name = input(f'Type the name of the file you want to select. '
                            f'Press enter to choose default "{default_input_file_name}"')
    if not input_file_name:
        input_file_name = default_input_file_name

    filename = os.path.join(default_input_file_path, input_file_name)  # We create new filename

    return filename


if __name__ == "__main__":
    main()
