import pandas as pd
import numpy as np
import duckdb
from duckdb import col, when, sql_expr, coalesce
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler
import time
import joblib
import os
from .helpers.visualization import Visualization


class FeatureEngineering:
    '''
        Keeps original data in tables and creates new Views/Micto Tables 
    '''

    def __init__(self, connector:duckdb.DuckDBPyConnection):
        self.connector = connector


    def application_train_test(self, tbl_name:str='application_train'):

        # data cleaning
        tbl = self.connector.table(tbl_name)

        tbl = tbl.select(''' 
            * EXCLUDE(
                DAYS_REGISTRATION, DAYS_ID_PUBLISH, AMT_GOODS_PRICE,
                WEEKDAY_APPR_PROCESS_START, HOUR_APPR_PROCESS_START,
                REG_REGION_NOT_LIVE_REGION, REG_REGION_NOT_WORK_REGION, 
                LIVE_REGION_NOT_WORK_REGION, REG_CITY_NOT_LIVE_CITY, 
                AMT_REQ_CREDIT_BUREAU_HOUR, AMT_REQ_CREDIT_BUREAU_DAY, 
                AMT_REQ_CREDIT_BUREAU_WEEK, AMT_REQ_CREDIT_BUREAU_MON
            )
        ''')

        tbl = tbl.select("COLUMNS(c -> NOT regexp_matches(c, '(AVG|MODE,MEDI)$'))")


        tbl = tbl.with_columns(
            YEARS_BIRTH=(col('DAYS_BIRTH') * -1 ) / 365,
            YEARS_EMPLOYED=(
                    when(col('DAYS_EMPLOYED') > 0).then(0)
                        .otherwise((col('DAYS_EMPLOYED') * -1)/365)
                ),
            EXT_SOURCE_MEAN = sql_expr('''
                list_avg(
                    list_filter([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3], x -> x IS NOT NULL)
                )
            ''')
            ).select('* EXCLUDE (DAYS_EMPLOYED, DAYS_BIRTH)')

        tbl = tbl.query(
            virtual_table_name='__THIS__', 
            sql_query='''
                WITH t AS (
                    SELECT * 
                        EXCLUDE(FLAG_MOBIL, FLAG_EMP_PHONE, FLAG_WORK_PHONE, FLAG_CONT_MOBILE, FLAG_PHONE, FLAG_EMAIL),
                        list_value(unpack(COLUMNS('^FLAG_DOCUMENT_.*$'))).list_sum() AS DOC_COUNT,
                        (
                            FLAG_MOBIL + FLAG_EMP_PHONE + FLAG_WORK_PHONE + FLAG_CONT_MOBILE + FLAG_PHONE + FLAG_EMAIL
                        ) AS contacts_count
                    FROM __THIS__
                ) 
                SELECT COLUMNS(c -> NOT regexp_matches(c, '^FLAG_DOCUMENT_'))
                FROM t
            ''')

        # encode values 
        tbl = tbl.query(
            virtual_table_name='__THIS__',
            sql_query='''
                WITH t AS (
                    SELECT 
                        * EXCLUDE (CODE_GENDER, FLAG_OWN_CAR, FLAG_OWN_REALTY),
                        CASE 
                            WHEN FLAG_OWN_CAR = 'Y' THEN 1
                            WHEN FLAG_OWN_CAR = 'N' THEN 0
                            ELSE -1
                        END AS CODE_GENDER, 
                        CASE 
                            WHEN FLAG_OWN_REALTY = 'Y' THEN 1
                            WHEN FLAG_OWN_REALTY = 'N' THEN 0
                            ELSE -1
                        END AS FLAG_OWN_REALTY, 
                        CASE 
                            WHEN CODE_GENDER = 'M' THEN 1
                            WHEN CODE_GENDER = 'F' THEN 0
                            ELSE 2
                        END AS CODE_GENDER
                    FROM __THIS__
                )
                SELECT * FROM t;
            '''
        )
        
        tbl = self.__label_encoding(tbl, 'NAME_EDUCATION_TYPE')
        tbl = self.__label_encoding(tbl, 'NAME_INCOME_TYPE')
        tbl = self.__label_encoding(tbl, 'NAME_FAMILY_STATUS')
        tbl = self.__label_encoding(tbl, 'OCCUPATION_TYPE')
        tbl = self.__label_encoding(tbl, 'ORGANIZATION_TYPE')

        return tbl


    def bureau_balance_prep(self, table_name:str='bureau_balance') -> duckdb.DuckDBPyRelation:

        tbl = self.connector.table(table_name)

        tbl = self.__label_encoding(tbl, 'STATUS')

        grouped_tbl = tbl.group_by('SK_ID_BUREAU').agg('''
                min(STATUS) AS STATUS_min,
                round(mean(STATUS)) AS STATUS_mean,
                max(STATUS) AS STATUS_max,
                sum(STATUS) AS STATUS_sum,
                round(quantile(STATUS, 0.1)) AS STATUS_10q, 
                round(quantile(STATUS, 0.9)) AS STATUS_90q, 
                count(DISTINCT(STATUS)) AS STATUS_count
            '''
        )

        return grouped_tbl


    def bureau_prep(self, tbl_name:str='bureau') -> duckdb.DuckDBPyRelation:
        '''
            Group By SK_ID_CURR and calculate columns based on .ipynd file
        '''

        bureau_tbl = self.connector.table(tbl_name)

        # join Bureau Balance
        bureau_balance = self.bureau_balance_prep()
        bureau_tbl = bureau_tbl.set_alias('b')\
            .join(
                bureau_balance.set_alias('bb'),
                condition='b.SK_ID_BUREAU = bb.SK_ID_BUREAU',
                how='left'
            )

        bureau_tbl = bureau_tbl.with_columns(
            CREDIT_DURATION = (
                    (- col('DAYS_CREDIT') + col('DAYS_ENDDATE_FACT'))
                ) / 365,
            ENDDATE_DIFF = (
                col('DAYS_CREDIT_ENDDATE') - col('DAYS_ENDDATE_FACT')
            ),
            DEBT_PCT = col('AMT_CREDIT_SUM') / col('AMT_CREDIT_SUM_DEBT'),
            CREDIT_TO_ANNUITY_RATIO = col('AMT_CREDIT_SUM') / col('AMT_ANNUITY'),
            CREDIT_DAY_OVERDUE_FLAG = when(
                col('CREDIT_DAY_OVERDUE') > 0
            ).then(1).otherwise(0),
            LG_OVERDUE_FLAG = when(
                col('CREDIT_DAY_OVERDUE') > 120
            ).then(1).otherwise(0)
        )

        # aggragate main table
        bureau_tbl_grouped = bureau_tbl.group_by('SK_ID_CURR').agg(
            '''
                mean(DAYS_CREDIT) AS DAYS_CREDIT_mean,
                max(DAYS_CREDIT) AS DAYS_CREDIT_max,
                mean(CREDIT_DAY_OVERDUE) AS CREDIT_DAY_OVERDUE_mean,
                max(CREDIT_DAY_OVERDUE) AS CREDIT_DAY_OVERDUE_max,
                mean(DAYS_CREDIT_ENDDATE) AS DAYS_CREDIT_ENDDATE_mean,
                max(DAYS_CREDIT_ENDDATE) AS DAYS_CREDIT_ENDDATE_max,
                mean(DAYS_ENDDATE_FACT) AS DAYS_ENDDATE_FACT_mean,
                max(DAYS_ENDDATE_FACT) AS DAYS_ENDDATE_FACT_max,
                mean(AMT_CREDIT_MAX_OVERDUE) AS AMT_CREDIT_MAX_OVERDUE_mean,
                max(AMT_CREDIT_MAX_OVERDUE) AS AMT_CREDIT_MAX_OVERDUE_max,
                mean(CNT_CREDIT_PROLONG) AS CNT_CREDIT_PROLONG_mean,
                max(CNT_CREDIT_PROLONG) AS CNT_CREDIT_PROLONG_max,
                mean(AMT_CREDIT_SUM) AS AMT_CREDIT_SUM_mean,
                max(AMT_CREDIT_SUM) AS AMT_CREDIT_SUM_max,
                mean(AMT_CREDIT_SUM_DEBT) AS AMT_CREDIT_SUM_DEBT_mean,
                max(AMT_CREDIT_SUM_DEBT) AS AMT_CREDIT_SUM_DEBT_max,
                mean(AMT_CREDIT_SUM_LIMIT) AS AMT_CREDIT_SUM_LIMIT_mean,
                max(AMT_CREDIT_SUM_LIMIT) AS AMT_CREDIT_SUM_LIMIT_max,
                mean(AMT_CREDIT_SUM_OVERDUE) AS AMT_CREDIT_SUM_OVERDUE_mean,
                max(AMT_CREDIT_SUM_OVERDUE) AS AMT_CREDIT_SUM_OVERDUE_max,
                max(CREDIT_TYPE) AS CREDIT_TYPE,
                mean(DAYS_CREDIT_UPDATE) AS DAYS_CREDIT_UPDATE_mean,
                max(DAYS_CREDIT_UPDATE) AS DAYS_CREDIT_UPDATE_max,
                mean(AMT_CREDIT_SUM_OVERDUE) AS AMT_CREDIT_SUM_OVERDUE_mean,
                max(AMT_ANNUITY) AS AMT_ANNUITY_max,
                any_value(STATUS_min) AS STATUS_min,
                any_value(STATUS_mean) AS STATUS_mean,
                any_value(STATUS_max) AS STATUS_max,
                any_value(STATUS_sum) AS STATUS_sum,
                any_value(STATUS_10q) AS STATUS_10q,
                any_value(STATUS_90q) AS STATUS_90q,
                any_value(STATUS_count) AS STATUS_count,
            '''
        )

        # preprcocess credit with Active-status
        act_bureau_tbl = bureau_tbl.filter("CREDIT_ACTIVE = 'Active'").group_by('SK_ID_CURR')
        act_bureau_tbl = act_bureau_tbl.agg(
            '''
                mean(AMT_CREDIT_MAX_OVERDUE) AS AMT_CREDIT_MAX_OVERDUE_mean, 
                max(AMT_CREDIT_MAX_OVERDUE) AS AMT_CREDIT_MAX_OVERDUE_max, 
                mean(CNT_CREDIT_PROLONG) AS CNT_CREDIT_PROLONG_mean,
                max(CNT_CREDIT_PROLONG) AS CNT_CREDIT_PROLONG_max,
                mean(CREDIT_DURATION) AS CREDIT_DURATION_mean,
                mean(AMT_CREDIT_SUM) AS AMT_CREDIT_SUM_mean,
                max(AMT_CREDIT_SUM) AS AMT_CREDIT_SUM_max,
                mean(DEBT_PCT) AS DEBT_PCT_mean,
                max(DEBT_PCT) AS DEBT_PCT_max,
                mean(AMT_ANNUITY) FILTER (AMT_ANNUITY IS NOT NULL) AS AMT_ANNUITY_mean,
                max(AMT_ANNUITY) FILTER (AMT_ANNUITY IS NOT NULL) AS AMT_ANNUITY_max,
            '''
        )

        # preprcocess credit with Closed-status
        cl_bureau_tbl = bureau_tbl.filter("CREDIT_ACTIVE = 'Closed'").group_by('SK_ID_CURR')
        cl_bureau_tbl = cl_bureau_tbl.agg(
            '''
                mean(AMT_CREDIT_MAX_OVERDUE) FILTER (AMT_CREDIT_MAX_OVERDUE IS NOT NULL) AS AMT_CREDIT_MAX_OVERDUE_mean, 
                max(AMT_CREDIT_MAX_OVERDUE) FILTER (AMT_CREDIT_MAX_OVERDUE IS NOT NULL) AS AMT_CREDIT_MAX_OVERDUE_max, 
                mean(CREDIT_DURATION) FILTER (CREDIT_DURATION IS NOT NULL) AS CREDIT_DURATION_mean,
                max(CREDIT_DURATION) FILTER (CREDIT_DURATION IS NOT NULL) AS CREDIT_DURATION_max,
                mean(ENDDATE_DIFF) FILTER (ENDDATE_DIFF IS NOT NULL) AS ENDDATE_DIFF_mean,
                max(ENDDATE_DIFF) FILTER (ENDDATE_DIFF IS NOT NULL) AS ENDDATE_DIFF_max,
                mean(AMT_CREDIT_SUM) AS AMT_CREDIT_SUM_mean,
                max(AMT_CREDIT_SUM) AS AMT_CREDIT_SUM_max,
                mean(AMT_ANNUITY) FILTER (AMT_ANNUITY IS NOT NULL) AS AMT_ANNUITY_mean,
                max(AMT_ANNUITY) FILTER (AMT_ANNUITY IS NOT NULL) AS AMT_ANNUITY_max,
                sum(CREDIT_DAY_OVERDUE_FLAG) AS CREDIT_DAY_OVERDUE_FLAG_count, 
                sum(LG_OVERDUE_FLAG) AS LG_OVERDUE_FLAG_count
            '''
        )

        bureau_tbl_grouped = bureau_tbl_grouped.set_alias('bureau_tbl')\
            .join(
                act_bureau_tbl.set_alias('act_bureau_tbl'), 
                condition='bureau_tbl.SK_ID_CURR = act_bureau_tbl.SK_ID_CURR',
                how='left'
            )

        bureau_tbl_grouped = bureau_tbl_grouped.set_alias('bureau_tbl')\
            .join(
                cl_bureau_tbl.set_alias('cl_bureau_tbl'), 
                condition='bureau_tbl.SK_ID_CURR = cl_bureau_tbl.SK_ID_CURR',
                how='left'
            )

        bureau_tbl_grouped = self.__label_encoding(bureau_tbl_grouped, 'CREDIT_TYPE')
        
        return bureau_tbl_grouped


    def credit_card_balance_prep(self, tbl_name:str='credit_card_balance') -> duckdb.DuckDBPyRelation:

        tbl = self.connector.table(tbl_name)

        tbl = tbl.with_columns(
            PAYMENT_RECEIVABLE_ratio = col('AMT_PAYMENT_CURRENT') / col('AMT_RECIVABLE'),
        )

        grouped_tbl = tbl.group_by('SK_ID_CURR')\
            .agg('''
                quantile(AMT_PAYMENT_CURRENT, 0.15) AS AMT_PAYMENT_CURRENT_15q,
                mean(AMT_PAYMENT_CURRENT) AS AMT_PAYMENT_CURRENT_mean,
                max(AMT_PAYMENT_CURRENT) AS AMT_PAYMENT_CURRENT_max,
                mean(AMT_RECIVABLE) AS AMT_RECIVABLE_mean,
                max(AMT_RECIVABLE) AS AMT_RECIVABLE_max,
                min(AMT_BALANCE) AS AMT_BALANCE_min,
                mean(AMT_BALANCE) AS AMT_BALANCE_mean,
                max(AMT_BALANCE) AS AMT_BALANCE_max,
                mean(AMT_CREDIT_LIMIT_ACTUAL) AS AMT_CREDIT_LIMIT_ACTUAL_mean,
                mean(AMT_DRAWINGS_CURRENT) AS AMT_DRAWINGS_CURRENT_mean,
                max(AMT_DRAWINGS_CURRENT) AS AMT_DRAWINGS_CURRENT_max,
                mean(AMT_DRAWINGS_POS_CURRENT) AS AMT_DRAWINGS_POS_CURRENT_mean,
                max(AMT_DRAWINGS_POS_CURRENT) AS AMT_DRAWINGS_POS_CURRENT_max,
                min(AMT_INST_MIN_REGULARITY) AS AMT_INST_MIN_REGULARITY_min,
                mean(AMT_INST_MIN_REGULARITY) AS AMT_INST_MIN_REGULARITY_mean,
                max(AMT_INST_MIN_REGULARITY) AS AMT_INST_MIN_REGULARITY_max,
                mean(PAYMENT_RECEIVABLE_ratio) AS PAYMENT_RECEIVABLE_ratio_mean,
                mean(AMT_BALANCE) / mean(AMT_CREDIT_LIMIT_ACTUAL) AS balance_credit_ratio,
                min(SK_DPD) AS SK_DPD_min,
                mean(SK_DPD) AS SK_DPD_mean,
                max(SK_DPD) AS SK_DPD_max,
                count(SK_ID_PREV) AS history,
                count(DISTINCT (NAME_CONTRACT_STATUS)) AS NAME_CONTRACT_STATUS_nchanges,
            ''').order('SK_ID_CURR')

        grouped_tbl = grouped_tbl.with_columns(
            has_history_flag = 1
        )

        return grouped_tbl


    def pos_cash_balance(self, tbl_name:str='pos_cash_balance') -> duckdb.DuckDBPyRelation:

        tbl = self.connector.table(tbl_name)

        grouped_tbl = tbl.group_by('SK_ID_CURR')\
            .agg('''
                count(DISTINCT (SK_ID_PREV)) AS number_of_credits, 
                mean(CNT_INSTALMENT_FUTURE) / 
                    (mean(CNT_INSTALMENT) + mean(CNT_INSTALMENT_FUTURE)) AS remained_to_pay,
                count(DISTINCT (NAME_CONTRACT_STATUS)) AS NAME_CONTRACT_STATUS_nchanges,
                last(CNT_INSTALMENT_FUTURE) - last(CNT_INSTALMENT) AS remained_to_pay_during_curr,
                mean(SK_DPD) AS SK_DPD_pos_cash_mean,
                min(SK_DPD) AS SK_DPD_pos_cash_min,
                max(SK_DPD) AS SK_DPD_pos_cash_max,
                mean(SK_DPD_DEF) AS SK_DPD_DEF_pos_cash_mean,
                min(SK_DPD_DEF) AS SK_DPD_DEF_pos_cash_min,
                max(SK_DPD_DEF) AS SK_DPD_DEF_pos_cash_max,
            ''')

        return grouped_tbl


    def installments_payments(self, tbl_name:str='installments_payments') -> duckdb.DuckDBPyRelation:

        tbl = self.connector.table(tbl_name)

        tbl = tbl.with_columns(
            PYMNT_RATIO = col('AMT_PAYMENT') / col('AMT_INSTALMENT'),
            DIFF_INST_PYMNT = col('DAYS_ENTRY_PAYMENT') - col('DAYS_INSTALMENT')
        )

        grouped_tbl = tbl.group_by('SK_ID_CURR')\
            .agg('''
                mean(AMT_INSTALMENT) AS AMT_INSTALMENT_mean, 
                max(AMT_INSTALMENT) AS AMT_INSTALMENT_max,
                min(AMT_INSTALMENT) AS AMT_INSTALMENT_min,
                quantile(AMT_INSTALMENT, 0.95) AS AMT_INSTALMENT_95q,
                mean(AMT_PAYMENT) AS AMT_PAYMENT_mean, 
                max(AMT_PAYMENT) AS AMT_PAYMENT_max,
                min(AMT_PAYMENT) AS AMT_PAYMENT_min,
                mean(PYMNT_RATIO) AS PYMNT_RATIO_mean, 
                max(DIFF_INST_PYMNT) AS DIFF_INST_PYMNT_max,
                max(DIFF_INST_PYMNT) AS DIFF_INST_PYMNT_max,
            ''')

        return grouped_tbl

    
    def previous_application(self, tbl_name:str='previous_application') -> duckdb.DuckDBPyRelation:

        tbl = self.connector.table(tbl_name)

        tbl = tbl.with_columns(
            AMT_APPl_CREDIT_DIFF = (col('AMT_APPLICATION') - col('AMT_CREDIT')) / col('AMT_CREDIT'),
        )

        tbl = self.__label_encoding(tbl, 'NAME_CASH_LOAN_PURPOSE')
        tbl = self.__label_encoding(tbl, 'NAME_CONTRACT_STATUS')


        grouped_tbl = tbl.group_by('SK_ID_CURR')\
            .agg('''
                min(AMT_ANNUITY) AS AMT_ANNUITY_min,
                mean(AMT_ANNUITY) AS AMT_ANNUITY_mean,
                max(AMT_ANNUITY) AS AMT_ANNUITY_max,
                min(AMT_CREDIT) AS AMT_CREDIT_min,
                mean(AMT_CREDIT) AS AMT_CREDIT_mean,
                max(AMT_CREDIT) AS AMT_CREDIT_max,
                (mean(AMT_APPLICATION) / mean(AMT_CREDIT)) AS prev_appl_credit_ratio,
                mean(RATE_DOWN_PAYMENT) AS RATE_DOWN_PAYMENT_mean,
                (mean(DAYS_FIRST_DUE - DAYS_LAST_DUE) * -1) / 365 AS prev_actual_duration,
                (sum(AMT_CREDIT) / sum(CNT_PAYMENT)) / sum(AMT_CREDIT) AS amt_per_pymnt_pct,
                mean(RATE_DOWN_PAYMENT) AS RATE_DOWN_PAYMENT_mean,
                max(RATE_DOWN_PAYMENT) AS RATE_DOWN_PAYMENT_max,
                min(RATE_DOWN_PAYMENT) AS RATE_DOWN_PAYMENT_min,
                mean(CNT_PAYMENT) AS CNT_PAYMENT_mean,
                min(CNT_PAYMENT) AS CNT_PAYMENT_min,
                max(CNT_PAYMENT) AS CNT_PAYMENT_max,
                mean(AMT_APPl_CREDIT_DIFF) AS AMT_APPl_CREDIT_DIFF_mean,
                min(AMT_APPl_CREDIT_DIFF) AS AMT_APPl_CREDIT_DIFF_min,
                max(AMT_APPl_CREDIT_DIFF) AS AMT_APPl_CREDIT_DIFF_max,
                min(NAME_CASH_LOAN_PURPOSE) AS NAME_CASH_LOAN_PURPOSE_min,
                max(NAME_CASH_LOAN_PURPOSE) AS NAME_CASH_LOAN_PURPOSE_max,
                min(NAME_CONTRACT_STATUS) AS NAME_CONTRACT_STATUS_min,
                max(NAME_CONTRACT_STATUS) AS NAME_CONTRACT_STATUS_max
            ''')

        return grouped_tbl


    def __label_encoding(self, table:duckdb.DuckDBPyRelation, column_label:str) -> duckdb.DuckDBPyRelation:

        table = table.query(
            virtual_table_name='__THIS__',
            sql_query=f'''
                WITH encoded_tbl AS (
                    SELECT 
                        "{column_label}",
                        row_number() OVER () - 1 as enc_value
                    FROM (
                        SELECT DISTINCT "{column_label}"
                        FROM __THIS__
                    )
                )
                SELECT __THIS__.* EXCLUDE ("{column_label}"), 
                    encoded_tbl.enc_value AS "{column_label}"
                FROM __THIS__
                LEFT JOIN encoded_tbl USING ("{column_label}");
            '''
        ) 

        return table


    def join_tables(self, train_tbl:duckdb.DuckDBPyRelation, tbls:list[duckdb.DuckDBPyRelation]):

        main_tbl = train_tbl

        for t in tbls:

            main_tbl = main_tbl.set_alias('train_tbl')\
                .join(
                    t.set_alias('joined_tbl'), 
                    condition='train_tbl.SK_ID_CURR = joined_tbl.SK_ID_CURR',
                    how='left'
                )

        return main_tbl


    def data_cleaning(self, tbl:duckdb.DuckDBPyRelation) -> duckdb.DuckDBPyRelation:

        # Exclude id's from the tables 
        tbl = tbl.select("COLUMNS (c -> NOT regexp_matches(c, '^SK_ID_CURR_'))")

        # deal with infinity values
        tbl = tbl.with_columns(
            pymnt_days_diff_norm = when(
                    (col('pymnt_days_diff_norm') == np.inf) 
                    | (col('pymnt_days_diff_norm') == -np.inf)
                ).then(0).otherwise(col('pymnt_days_diff_norm')),
            debt_to_credit = when(
                    (col('debt_to_credit') == np.inf) 
                    | (col('debt_to_credit') == -np.inf)
                ).then(0).otherwise(col('debt_to_credit')),
            prev_appl_credit_ratio = when(
                    (col('prev_appl_credit_ratio') == np.inf) 
                    | (col('prev_appl_credit_ratio') == -np.inf)
                ).then(0).otherwise(col('prev_appl_credit_ratio')),
            overdue_norm = when(
                    (col('overdue_norm') == np.inf) 
                    | (col('overdue_norm') == -np.inf)
                ).then(0).otherwise(col('overdue_norm')),
            RATE_DOWN_PAYMENT_mean = when(
                    (col('RATE_DOWN_PAYMENT_mean') == np.inf) 
                    | (col('RATE_DOWN_PAYMENT_mean') == -np.inf)
                ).then(0).otherwise(col('RATE_DOWN_PAYMENT_mean')),
            SK_DPD_pos_cash = when(
                    (col('SK_DPD_pos_cash') == np.inf) 
                    | (col('SK_DPD_pos_cash') == -np.inf)
                ).then(0).otherwise(col('SK_DPD_pos_cash')),
            amt_per_pymnt_pct = when(
                    (col('amt_per_pymnt_pct') == np.inf) 
                    | (col('amt_per_pymnt_pct') == -np.inf)
                ).then(0).otherwise(col('amt_per_pymnt_pct')),
            has_history =  when(
                    sql_expr('has_history IS NULL')
                ).then(0).otherwise(col('has_history'))
        )

        # EXT_SOURCE_1 & EXT_SOURCE_2 values imputation
        # group table and then create impute values
        df_to_impute = tbl.query(
            virtual_table_name='__THIS__', 
            sql_query='''
                SELECT 
                    SK_ID_CURR,
                    EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3, 
                    pymnt_days_diff_norm, debt_to_credit, overdue_norm, CREDIT_ACTIVE,
                    CNT_CREDIT_PROLONG, RATE_DOWN_PAYMENT_mean, SK_DPD_pos_cash, 
                    amt_per_pymnt_pct, prev_appl_credit_ratio, 
                    NAME_CONTRACT_STATUS_nchanges, remained_to_pay, prev_actual_duration,
                    AMT_ANNUITY, YEARS_EMPLOYED, YEARS_BIRTH,  
                    AMT_INCOME_TOTAL, AMT_CREDIT
                FROM __THIS__;
            '''
        ).to_df()

        # visulize and show how the data is influenced by imputation
        features = '''EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3, pymnt_days_diff_norm, debt_to_credit, overdue_norm, CREDIT_ACTIVE, CNT_CREDIT_PROLONG, RATE_DOWN_PAYMENT_mean, SK_DPD_pos_cash, amt_per_pymnt_pct, prev_appl_credit_ratio, NAME_CONTRACT_STATUS_nchanges, remained_to_pay, prev_actual_duration'''.strip().split(', ')

        imputed_df = self.knn_imputer(df_to_impute, features=features)

        features_discrete_query = [f'ifnull(__THIS__.{f}, mod_tbl.{f}) AS {f}' for f in features]
        str_queries = ', '.join(features_discrete_query)

        tbl = tbl.query(
            virtual_table_name='__THIS__',
            sql_query=f'''
                SELECT __THIS__.* REPLACE (
                    {str_queries}
                )
                FROM __THIS__
                LEFT JOIN imputed_df AS mod_tbl
                    ON __THIS__.SK_ID_CURR = mod_tbl.SK_ID_CURR;
            '''
        )

        return tbl


    def knn_imputer(self, df:pd.DataFrame, features:list[str]):

        # load or train models:
        if os.path.exists('/Users/okarasevic1/Documents/HomeCreditDefaults/data/models/knn_imputer.pkl'):
            print('Load models from directory.')
            scaler = joblib.load('/Users/okarasevic1/Documents/HomeCreditDefaults/data/models/min_max_scaler.pkl')
            df_scaled = pd.DataFrame(scaler.transform(df), columns=df.columns)
            imputer = joblib.load('/Users/okarasevic1/Documents/HomeCreditDefaults/data/models/knn_imputer.pkl')

        else:
            # initialize te model and train it, and save into file
            print('Train models from data.')
            scaler = MinMaxScaler()
            scaler.fit(df)

            # prepare data 
            df_scaled = pd.DataFrame(scaler.transform(df), columns=df.columns)

            start_training_time = time.time()
            imputer = KNNImputer(n_neighbors=2, weights='distance')
            imputer.fit(df_scaled)
            end_training_time = time.time()

            print(f'KNN-Imputer Training Time: {end_training_time - start_training_time}')
            # save models
            joblib.dump(scaler, filename='/Users/okarasevic1/Documents/HomeCreditDefaults/data/models/min_max_scaler.pkl')
            joblib.dump(imputer, filename='/Users/okarasevic1/Documents/HomeCreditDefaults/data/models/knn_imputer.pkl')

        # perform imputation and return back to the original data, unscaled
        if os.path.exists('/Users/okarasevic1/Documents/HomeCreditDefaults/data/kaggle_dataset/dataset_parquet/mod_table.parquet'):
            df_imputed = pd.read_parquet('/Users/okarasevic1/Documents/HomeCreditDefaults/data/kaggle_dataset/dataset_parquet/mod_table.parquet')
            print('Load table from the file')
        else:
            df_imputed_scaled = pd.DataFrame(imputer.transform(df_scaled), columns=df.columns)
            df_imputed = pd.DataFrame(scaler.inverse_transform(df_imputed_scaled), columns=df.columns)
            df_imputed.to_parquet('/Users/okarasevic1/Documents/HomeCreditDefaults/data/kaggle_dataset/dataset_parquet/mod_table.parquet')


        plot_imgs = Visualization()
        # plot_imgs.visualize_data(df, df_imputed, features)

        return df_imputed


    def normalize_columns(self, tbl_to_prep:duckdb.DuckDBPyRelation) -> duckdb.DuckDBPyRelation:

        # Round categoric columns after imputation 
        tbl_to_prep = tbl_to_prep.select('* EXCLUDE ("history", "AMT_BALANCE_mean", "SK_DPD_mean", "balance_credit_ratio")')

        tbl = tbl_to_prep.with_columns(
            NAME_CONTRACT_STATUS_nchanges = when(col('NAME_CONTRACT_STATUS_nchanges').is_null())\
                .then(col('NAME_CONTRACT_STATUS_nchanges').mean().over())\
                .otherwise(col('NAME_CONTRACT_STATUS_nchanges')),
            OCCUPATION_TYPE = when(
                col('OCCUPATION_TYPE').is_null() 
                    | col('NAME_INCOME_TYPE').isin(3, 6, 7)
                )\
                .then(0).otherwise(col('OCCUPATION_TYPE')),
        )

        # fill small missing values with mean-values and leave other values as NaN 
        col2fill = tbl.query(
            virtual_table_name='__THIS__',
            sql_query='''
                SELECT column_name FROM 
                    (SUMMARIZE __THIS__) AS summary
                WHERE summary.null_percentage > 0.0 
                    AND summary.null_percentage < 1.0
                ORDER BY summary.null_percentage DESC;
            '''
        ).to_df()['column_name'].to_list()

        discrete_queries = [f'ifnull({t_col}, mean({t_col}) OVER ()) AS {t_col}' for t_col in col2fill]
        sql_ifnull_query = ', '.join(discrete_queries)

        tbl = tbl.query(
            virtual_table_name='__THIS__',
            sql_query=f'''
                SELECT * REPLACE (
                    {sql_ifnull_query}
                )
                FROM __THIS__
            '''
        )

        # table ready for training
        return tbl






        






