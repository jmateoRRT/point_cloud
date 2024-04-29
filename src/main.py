import os
from plotting import Plotter
from data_processor import DataProcessor

"""
The user must write here default selections or type them accordingly in the command line
"""
# File operations
default_input_file_name = "data.txt"
default_input_file_path = "data/raw/"


def main():
    print_menu()
    choice = input("Enter your choice (1, 2, 3): ")

    if choice == "1":  # FILTER .TXT FILES
        filter_txt_files()
    elif choice == "2":
        plot_2d_profiles()
    elif choice == "3":
        plot_3d_profiles()
    else:
        print("Invalid choice. Please enter 1, 2, or 3.")


def input_filename():
    """
    This function asks the user to type the name of the file to work with.
    It will return the complete path of the file, filename
    """

    print(f'This script can manage .txt files from "{default_input_file_path}"')
    input_file_name = input(f'Type the name of the file you want to select. '
                            f'Press enter to choose default "{default_input_file_name}"')
    if not input_file_name:
        input_file_name = default_input_file_name

    filename = os.path.join(default_input_file_path, input_file_name)  # We create new filename

    return filename


def print_menu():
    print("What do you want to do?:")
    print("1. Edit .txt files")
    print("2. Plot 2D profiles")
    print("3. Plot 3D profiles")


def filter_txt_files():
    from file_operations import FileFiltering
    filename = input_filename()

    choice = input(f"What do you want to do with {filename}?\n"
                   "1. Downsample by a factor of X\n"
                   "2. Trim\n"
                   "3. Extract a 2D profile\n")

    if choice == "1":  # DOWNSAMPLE
        factor = input("Type a factor of txt_downsampling. [Press enter for default] ")
        if factor:
            factor = int(factor)
        else:
            factor = None
        FileFiltering.txt_downsampling(filename, None, factor)

    if choice == 2:
        # TODO: Write code here
        pass
    elif choice == 3:
        # TODO: Write code here
        pass


def plot_2d_profiles():
    #  TODO write
    pass


def plot_3d_profiles():
    #  TODO write code
    pass


if __name__ == "__main__":
    main()
