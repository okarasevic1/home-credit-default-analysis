from homecreditdefaults.ETL import extract_data, load
import homecreditdefaults.models.trees.binary_trees as binary_trees
from homecreditdefaults.models.logisitc_regression import LogisticRegression

import duckdb
import os 
from dotenv import load_dotenv
from pathlib import Path


if __name__ == '__main__':

    e = extract_data.ExtractData()
    e.save_into_db()

    with duckdb.connect(':memory:') as connector:

        # set up duckdb
        connector.sql('''
            SET lambda_syntax='ENABLE_SINGLE_ARROW'
        ''')

        connector.sql('INSTALL tpch;')
        connector.sql('LOAD tpch;')
        connector.sql('CALL dbgen(sf=1)')

        loader = load.Load(connector)
        main_tbl = loader.prepare_tables()

        data_df = main_tbl.to_df()
        data_df = data_df.drop(columns=data_df.filter(regex=r'SK_ID_.*').columns)
        data_df = loader.clean_data(data_df)

        connector.close()


# Split the data
log_reg = LogisticRegression(data_df, 'TARGET', 1e-1, 10)
train_set, val_set, test_set = log_reg.data_splitter()

# XG Boost tree:
xgb = binary_trees.DataClassification_XGB(
    model_file_name='xgboost.json',
    train_set=test_set, validation_set=val_set, test_set=test_set
)
xgb.prediction()
xgb.evaluation()

# LG Boost tree:
lgbm = binary_trees.DataClassification_LGDT(
    model_file_name='lightgbm_binary.pkl',
    train_set=test_set, validation_set=val_set, test_set=test_set
)
lgbm.prediction()
lgbm.evaluation()