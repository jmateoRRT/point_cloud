import os
import argparse
from data_processing import DataProcessor, FileFiltering
from plotting import Plotter


def input_filename(input_file_path="data/raw/", input_file_name="data.txt"):
    """
    Returns the complete path of the file.
    """
    return os.path.join(input_file_path, input_file_name)


def filter_txt_files(choice, factor=None, indices=None, input_file_path="data/raw/", input_file_name="data.txt"):
    filename = input_filename(input_file_path, input_file_name)
    file_filtering = FileFiltering(filename)

    if choice == "1":
        file_filtering.txt_downsampling(factor=factor)
    elif choice == "2":
        file_filtering.txt_trimming()
    elif choice == "3":
        file_filtering.get_mean_profile(indices=indices)


def plot_profiles(plot_type, input_file_path="data/raw/", input_file_name="data.txt"):
    filename = input_filename(input_file_path, input_file_name)
    data_processor = DataProcessor(filename)
    indices = data_processor.get_indices()
    plotter = Plotter()
    if plot_type == "2d":
        plotter.plot_2d(data_processor.data, indices)
    elif plot_type == "3d":
        plotter.plot_3d(data_processor.data, indices)


def main(args=None):
    if args:
        if args.action == "filter":
            filter_txt_files(args.choice, args.factor, args.indices)
        elif args.action == "plot":
            plot_profiles(args.plot_type)
    else:
        interactive_menu()


def interactive_menu():
    print("What do you want to do?:")
    print("1. Edit .txt files")
    print("2. Plot 2D profiles")
    print("3. Plot 3D profiles")

    choice = input("Enter your choice (1, 2, 3): ")

    if choice == "1":
        interactive_filter_txt_files()
    elif choice == "2":
        plot_profiles("2d")
    elif choice == "3":
        plot_profiles("3d")
    else:
        print("Invalid choice. Please enter 1, 2, or 3.")


def interactive_filter_txt_files():
    filename = input_filename()
    file_filtering = FileFiltering(filename)

    choice = input(f"What do you want to do with {filename}?\n"
                   "1. Downsample by a factor of X\n"
                   "2. Trim\n"
                   "3. Extract a 2D profile\n")

    if choice == "1":
        factor = input("Type a factor of txt_downsampling. [Press enter for default] ")
        factor = int(factor) if factor else 10
        file_filtering.txt_downsampling(factor=factor)
    elif choice == "2":
        file_filtering.txt_trimming()
    elif choice == "3":
        indices = [int(i) for i in input("Enter indices to extract, separated by commas: ").split(",")]
        file_filtering.get_mean_profile(indices=indices)
    else:
        print("Invalid choice. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process and plot point cloud data.")
    subparsers = parser.add_subparsers(dest="action")

    filter_parser = subparsers.add_parser("filter", help="Filter .txt files")
    filter_parser.add_argument("choice", choices=["1", "2", "3"], help="Filtering action choice")
    filter_parser.add_argument("--factor", type=int, default=10, help="Downsampling factor")
    filter_parser.add_argument("--indices", type=int, nargs='+', help="Indices for extracting mean profile")

    plot_parser = subparsers.add_parser("plot", help="Plot profiles")
    plot_parser.add_argument("plot_type", choices=["2d", "3d"], help="Type of plot (2d or 3d)")

    args = parser.parse_args()

    if args.action:
        main(args)
    else:
        main()
