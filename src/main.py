from homecreditdefaults.ETL import extract_data, load
import homecreditdefaults.models.trees.binary_trees as binary_trees
from homecreditdefaults.models.logisitc_regression import LogisticRegression
from xgboost import DMatrix

import numpy as np
import pandas as pd
import duckdb
import os 
from dotenv import load_dotenv
from pathlib import Path


load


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

        # train data
        loader = load.Load(connector)
        main_tbl = loader.prepare_tables()
        data_df = main_tbl.to_df()

        # test data from Kaggle
        test_main_tbl = loader.prepare_tables(test=True)
        test_data_df = test_main_tbl.to_df()

        test_ndx = test_data_df['SK_ID_CURR']
        test_data_df['TARGET'] = pd.NA
        all_data_df = pd.concat((data_df, test_data_df))
        all_data_df = loader.clean_data(all_data_df)
        all_data_df = all_data_df.set_index(keys='SK_ID_CURR')

        # split the data:
        test_data_df = all_data_df.loc[test_ndx]
        data_df = all_data_df.drop(index=test_ndx)

        test_data_df = test_data_df.drop(['TARGET'], axis=1)

        test_data_df = test_data_df.drop(columns=test_data_df.filter(regex=r'SK_ID_.*').columns)
        data_df = data_df.drop(columns=data_df.filter(regex=r'SK_ID_.*').columns)

        connector.close()


# Split the training data
log_reg = LogisticRegression(data_df, 'TARGET', 1e-1, 10)
train_set, val_set, test_set = log_reg.data_splitter()
print(f'Train data')
print(f'Shape: {data_df.shape}')
print(f'Sample:\n {data_df.sample(10)}')

# Split the training data
print(f'\nTest data Kaggle')
print(f'Shape: {test_data_df.shape}')
print(f'Sample:\n {test_data_df.sample(10)}')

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

# predict test data:
# XGBoost tree
d_matrix_x = DMatrix(test_data_df)
xgb_result_df = pd.DataFrame(test_ndx)

xgb_result_df['TARGET_PROB'] = xgb.model.predict(d_matrix_x)
xgb_result_df['TARGET'] = np.around(xgb_result_df['TARGET_PROB'])

# LGBM tree
lgbm_result_df = pd.DataFrame(test_ndx)
lgbm_result_df['TARGET_PROB'] = lgbm.model.predict(test_data_df)
lgbm_result_df['TARGET'] = np.around(lgbm_result_df['TARGET_PROB'])


# save results 
SUB_SAMPLE_RES = Path(__file__).parent / 'submission'
if not SUB_SAMPLE_RES.exists():
    SUB_SAMPLE_RES.mkdir(parents=True, exist_ok=True)

xgb_result_df.to_csv(SUB_SAMPLE_RES / 'xgb_submission.csv', sep=',', header=True, index=False)
lgbm_result_df.to_csv(SUB_SAMPLE_RES / 'lgbm_submission.csv', sep=',', header=True, index=False)

print(f'XGB post-prediction imbalance: {xgb_result_df["TARGET"].value_counts(normalize=True)}')
print(f'LGBM post-prediction imbalance: {lgbm_result_df["TARGET"].value_counts(normalize=True)}')
