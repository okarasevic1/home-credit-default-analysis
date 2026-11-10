from ETL.extract_data import ExtractData
import duckdb

if __name__ == '__main__':

    with duckdb.connect(':memory:') as connector:

        e = ExtractData(connector=connector)
        e.save_into_db()

        connector.sql('SHOW TABLES;').show()
    
        connector.close()