import pandas as pd
import numpy as np
import duckdb
import os
from dotenv import load_dotenv
from pathlib import Path


load_dotenv()

HOME_DIR = Path(__file__).parents[2]
DATA_PATH = HOME_DIR / os.getenv('DATA_PATH', '/data')
KAGGLE_DS = DATA_PATH / 'kaggle_dataset'
PAQUET_STR_PATH = DATA_PATH / 'kaggle_dataset' / 'dataset_parquet'
if not PAQUET_STR_PATH.exists():
    PAQUET_STR_PATH.mkdir(parents=True, exist_ok=True)

class ExtractData:
    '''
        Convert csv-files into parquet files and store it 
    '''

    def __init__(self):
        self.dataset_path = KAGGLE_DS
        self.connect_duckdb()

    def connect_duckdb(self):
        try: 
            self.connector = duckdb.connect(':memory:')
        except duckdb.ConnectionException:
            raise duckdb.ConnectionException('unable to connect ot the DuckDB')
        print('Connection with DB established.')

    def save_into_db(self):
        # get the names of the data and filter unnecessary names out
        files_in_dataset = [
             file_name for file_name in os.listdir(KAGGLE_DS) if file_name.endswith('.csv')
            ]
        files_in_dataset.remove('HomeCredit_columns_description.csv')
        for f_name in files_in_dataset:
            f_path = str(KAGGLE_DS / f_name)
            tbl_name = f_name.lower().removesuffix('.csv')
            output_path = str(PAQUET_STR_PATH / f'{tbl_name}.parquet'
)
            if not os.path.exists(output_path):
                try:
                    query = f'''
                        COPY (
                            SELECT * FROM read_csv('{f_path}')
                        ) TO '{output_path}'
                        (FORMAT parquet, ROW_GROUP_SIZE 100_000);
                    '''
                    # convert csv as into parquet-file format
                    self.connector.sql(query)
                except duckdb.OutOfMemoryException:
                    raise duckdb.OutOfMemoryException('Change the limit of the data preprocessing')
                except duckdb.FatalException:
                    raise duckdb.FatalException

                print(f'{tbl_name} has been successfuly saved!')
            else:
                print(f'{tbl_name} already exists')
        self.connector.close()
        print(f'DB was closed successfuly!')