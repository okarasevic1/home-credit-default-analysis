from ETL.extract_data import ExtractData
import duckdb
from ETL.transform import TransformData

if __name__ == '__main__':

    e = ExtractData()
    e.save_into_db()

    with duckdb.connect(':memory:') as connector:

        tr = TransformData(connector=connector)
        tr.application_train_test('application_train.parquet')
        tr.application_train_test('application_test.parquet')
        tr.bureau('bureau.parquet')

        connector.sql('SELECT * FROM application_train LIMIT 5').show()
        connector.sql('SELECT * FROM bureau LIMIT 5').show()
        connector.sql('SHOW TABLES;').show()
        connector.close()