import pytest
import pandas as pd
from data_processing import DataProcessor, FileFiltering
from plotting import Plotter

# TODO To be reviewed, not correct


# Sample data for testing
sample_data = """1.0 0.0 2.0
2.0 0.0 3.0
3.0 0.0 4.0
4.0 1.0 5.0
5.0 1.0 6.0
6.0 1.0 7.0
"""


@pytest.fixture
def mock_open(mocker):
    mocker.patch("builtins.open", mocker.mock_open(read_data=sample_data))


@pytest.fixture
def mock_read_csv(mocker):
    mocker.patch("pandas.read_csv", return_value=pd.DataFrame({
        'x': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        'z': [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        'y': [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    }))


def test_data_processor_init(mock_read_csv):
    processor = DataProcessor("dummy.txt")
    data = processor.data
    assert isinstance(data, dict)
    assert len(data) == 2  # We have two unique 'z' values in the sample data
    assert data[0.0]['x'] == [1.0, 2.0, 3.0]
    assert data[0.0]['y'] == [2.0, 3.0, 4.0]


def test_get_indices(mocker, mock_read_csv):
    mocker.patch("builtins.input", return_value="0,1")
    processor = DataProcessor("dummy.txt")
    indices = processor.get_indices()
    assert indices == [0, 1]


def test_file_filtering_downsampling(mock_open):
    filtering = FileFiltering("dummy.txt")
    filtering.txt_downsampling(output_file_name="dummy_downsampled.txt", factor=2)

    with open("dummy_downsampled.txt", "r") as f:
        result = f.read()

    expected = "1.0 0.0 2.0\n4.0 1.0 5.0\n"
    assert result == expected


def test_plotter_2d(mocker, mock_read_csv):
    mocker.patch("matplotlib.pyplot.show")
    data_processor = DataProcessor("dummy.txt")
    plotter = Plotter()
    plotter.plot_2d(data_processor.data, [0, 1])


def test_plotter_3d(mocker, mock_read_csv):
    mocker.patch("matplotlib.pyplot.show")
    data_processor = DataProcessor("dummy.txt")
    plotter = Plotter()
    plotter.plot_3d(data_processor.data, [0, 1])


if __name__ == "__main__":
    pytest.main()
