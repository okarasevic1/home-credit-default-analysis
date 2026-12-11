from homecreditdefaults.ETL.extract_data import ExtractData
import duckdb
from duckdb import col, when, ListValue
from homecreditdefaults.ETL.load import Load


if __name__ == '__main__':

    e = ExtractData()
    e.save_into_db()

    with duckdb.connect(':memory:') as connector:

        # set up duckdb
        connector.sql('''
            SET lambda_syntax='ENABLE_SINGLE_ARROW'
        ''')

        connector.sql('INSTALL tpch;')
        connector.sql('LOAD tpch;')
        connector.sql('CALL dbgen(sf=1)')

        loader = Load(connector)
        main_tbl = loader.prepare_tables()
        cleaned_data = loader.clean_data(main_tbl)

        print(cleaned_data.columns)
        
        connector.close()