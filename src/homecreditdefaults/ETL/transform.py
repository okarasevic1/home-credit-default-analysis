import pandas as pd
import numpy as np
import duckdb
import os
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()

HOME_DIR = Path(__file__).parents[2]
DATA_PATH = HOME_DIR / os.getenv('DATA_PATH', '/data')
PAQUET_STR_PATH = DATA_PATH / 'kaggle_dataset' / 'dataset_parquet'


class TransformData:
    '''
        Loads data from parquet-files into DB if they not exists; 
    '''
    def __init__(self, 
             connector:duckdb.DuckDBPyConnection,
            ):
        
        self.connector = connector
        self.data_path = PAQUET_STR_PATH

    def _read_parquet_file(self, file_name:str) -> duckdb.DuckDBPyRelation:
        f_path = os.path.join(self.data_path, file_name)
        query = f'''
            SELECT * FROM read_parquet('{f_path}');
        '''

        try:
            tbl = self.connector.sql(query)
            return tbl
        except duckdb.ParserException:
            raise duckdb.ParserException(f'cannot read {file_name}')


    def files2tbl(self):
        file_names = [f for f in os.listdir(self.data_path) if f.endswith('.parquet')]
        for fn in file_names:
            self.columns_selection(fn)
        print('All files were converted into DuckDB Table')

    def columns_selection(self, file_name:str):
        tbl_name = file_name.removesuffix('.parquet')

        # check the existance of the table in DB:
        tbl_exists = self.connector.sql(f'''
            SELECT EXISTS (
                FROM information_schema.tables WHERE table_name = '{tbl_name}'
            ) AS t_exists;
        ''').to_df()
        tbl_exists = tbl_exists.iloc[0]['t_exists']

        if tbl_exists:
            print('Table is already in DB;')
            return None
        
        try:
            # read parquet and select columns 
            tbl = self._read_parquet_file(file_name)
            # create table
            self.connector.sql(f'''
                CREATE OR REPLACE TABLE {tbl_name} AS (
                    SELECT * FROM tbl
                );
            ''')
            if tbl_name in ('application_test', 'application_train'):
                self.connector.sql(f'''
                    ALTER TABLE {tbl_name}
                    ADD PRIMARY KEY (SK_ID_CURR);
                ''')
        except duckdb.Error as e:
            e(f'Occured error while reading a file {file_name}')

        
