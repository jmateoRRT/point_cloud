import unittest
from data_processing import DataProcessor, FileFiltering
from plotting import Plotter

class TestDataProcessor(unittest.TestCase):
    def test_txt_to_dict(self):
        processor = DataProcessor("test_data.txt")
        data = processor.data
        self.assertIsInstance(data, dict)
        self.assertIn(0.0, data)
        self.assertIn('x', data[0.0])
        self.assertIn('y', data)
