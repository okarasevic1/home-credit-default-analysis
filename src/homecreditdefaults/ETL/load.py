import pandas as pd
import numpy as np
import duckdb
from .transform import TransformData
from .feature_engineering import FeatureEngineering
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, RobustScaler

import os
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()

HOME_DIR = Path(__file__).parents[2]
DATA_PATH = HOME_DIR / os.getenv('DATA_PATH', '/data')
PAQUET_STR_PATH = DATA_PATH / 'kaggle_dataset' / 'dataset_parquet'

class Load:
    '''
        Creates View of all data with feature-engineered columns and prepared for training 
    '''
    def __init__(self, connector:duckdb.DuckDBPyConnection):
        self.connector = connector
        self.tr = TransformData(connector=connector)
        # Feature Engineering class
        self.feature_engine = FeatureEngineering(connector=connector)


    def prepare_tables(self):
        '''
            Function applies feature engineering methdos to the corresponded table and 
            combines them into one main table ready to the training
        '''
        # check whether the table is cached
        main_path = PAQUET_STR_PATH / 'main.parquet'

        if main_path.exists():
            main_tbl = self.connector.read_parquet(main_path)
            return main_tbl

        # load tables into DB
        self.tr.files2tbl()

        # prepare individul tables for training
        train_tbl = self.feature_engine.application_train_test()
        bureau_tbl = self.feature_engine.bureau_prep()
        credit_card_balance = self.feature_engine.credit_card_balance_prep()
        pos_cash_balance = self.feature_engine.pos_cash_balance()
        installments_payments =  self.feature_engine.installments_payments()
        previous_application = self.feature_engine.previous_application()

        # join on ID
        tbls = [bureau_tbl, credit_card_balance, pos_cash_balance, installments_payments, previous_application]
        main_tbl = self.feature_engine.join_tables(train_tbl, tbls)

        # cache the table 
        main_tbl.to_parquet(main_path)

        return main_tbl


    def clean_data(self, to_prep_df:pd.DataFrame, impute:bool=True) -> duckdb.DuckDBPyRelation:
        '''
            Data-cleaning for training with simple techniques: imputing and labels encoding
        '''

        # separate target and characteristic data
        data_x, data_y = to_prep_df.drop(labels=['TARGET'], axis=1), to_prep_df['TARGET']

        missing_pct = data_x.isnull().mean() * 100
        cols_to_drop = missing_pct[missing_pct > 50].index.tolist()
        df_clean = data_x.drop(columns=cols_to_drop)

        
        # divide different types of data
        numeric_cols = df_clean.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_cols = df_clean.select_dtypes(include=['object', 'str']).columns.tolist()

        # encode categorical values:
        encoder = LabelEncoder()
        for cat_col in categorical_cols:
            df_clean[cat_col] = encoder.fit_transform(df_clean[cat_col])

        df_clean = df_clean.replace(to_replace=[-np.inf, np.inf], value=np.nan)

        if impute:
            # impute missing values
            preprocessor = ColumnTransformer([
                ('num', Pipeline([
                    ('imputer', SimpleImputer()),
                ]), numeric_cols),
            ])

            df_clean[numeric_cols] = preprocessor.fit_transform(df_clean[numeric_cols])

        # concat data frames
        cols = df_clean.columns.tolist() + ['TARGET']
        df_clean = pd.concat((df_clean, data_y), ignore_index=True, axis=1)
        df_clean.columns = cols 
        
        return df_clean
