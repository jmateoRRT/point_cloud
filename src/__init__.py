import datetime
import logging
import os
from os.path import dirname, abspath

logfile_path = f"{dirname(dirname(abspath(__file__)))}{os.sep}logs{os.sep}{datetime.datetime.now():%Y_%m_%d_%H_%M_%S}.log"
logger = logging.getLogger(__name__)
logging.basicConfig(encoding='utf-8',
                    # format='%(levelname)s:%(asctime)s:%(name)s:%(filename)s:%(module)s:%(lineno)d:%(message)s',
                    handlers=[
                        logging.FileHandler(logfile_path),
                        logging.StreamHandler()
                    ],
                    level=logging.DEBUG)
