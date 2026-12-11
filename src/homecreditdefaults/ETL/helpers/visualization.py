import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
import scipy.stats as stats


class Visualization:


    def visualize_data(self, df_or:pd.DataFrame, df_imputed:pd.DataFrame, features:list[str]):
        
        for col in features:
            df_or_col = df_or[col]
            df_imp_col = df_imputed[col]

            self.distibution_plot(df_or_col, df_imp_col, col)
            self.box_plot(df_or_col, df_imp_col, col)
            self.ecdf_plot(df_or_col, df_imp_col, col)
            self.qq_plot(df_or_col, df_imp_col, col)


    def distibution_plot(self, df_or_col:pd.DataFrame, df_imputed_col:pd.DataFrame, col_name:str):
    
        fig, axes = plt.subplots(1, 2, figsize=(15, 10))

        # before: distribution + null indicator
        axes[0].set_xlim(left=0.1, right=df_or_col.max() + 1)

        sns.histplot(df_or_col, ax=axes[0], kde=True, color='red', alpha=0.5)
        axes[0].set_title(f'{col_name} - BEFORE (nulls: {df_or_col.isna().mean():.1%})')
        axes[0].axvline(df_or_col.median(), color='black', linestyle='--')
        
        # after KNN imputation
        axes[1].set_xlim(left=0.1, right=df_imputed_col.max() + 1)

        sns.histplot(df_imputed_col, ax=axes[1], kde=True, color='green', alpha=0.5)
        axes[1].set_title(f'{col_name} - AFTER KNN')
        axes[1].axvline(df_imputed_col.median(), color='blue', linestyle='--')

        plt.title(f'Distribution Plot: {col_name}')
        plt.tight_layout()
        plt.savefig(f'/Users/okarasevic1/Documents/HomeCreditDefaults/fig/distribution/{col_name}.png')
        plt.close()


    def box_plot(self, df_or_col:pd.DataFrame, df_imputed_col:pd.DataFrame, col_name:str):

        fig, axes = plt.subplots(1, 2, figsize=(15, 10))

        # before: distribution + null indicator
        axes[0].boxplot(df_or_col.dropna())
        axes[0].set_title(f'{col_name} - BEFORE KNN')
        
        # after KNN imputation
        axes[1].boxplot(df_imputed_col)
        axes[1].set_title(f'{col_name} - AFTER KNN')

        plt.title(f'Box Plot: {col_name}')
        plt.tight_layout()
        plt.savefig(f'/Users/okarasevic1/Documents/HomeCreditDefaults/fig/box_plot/{col_name}.png')
        plt.close()

    
    def ecdf_plot(self, df_or_col:pd.DataFrame, df_imputed_col:pd.DataFrame, col_name:str):

        df_or = pd.DataFrame(df_or_col.dropna())
        df_imputed = pd.DataFrame(df_imputed_col)

        fig, axes = plt.subplots(1, 2, figsize=(15, 10))

        # before: distribution + null indicator
        sns.ecdfplot(df_or, x=col_name, ax=axes[0])
        axes[0].set_title(f'{col_name} - BEFORE (nulls: {df_or[col_name].isna().mean():.1%})')
        
        # after KNN imputation
        sns.ecdfplot(df_imputed, x=col_name, ax=axes[1])
        axes[1].set_title(f'{col_name} - AFTER KNN')

        plt.title(f'ECDF:{col_name}')
        plt.tight_layout()
        plt.savefig(f'/Users/okarasevic1/Documents/HomeCreditDefaults/fig/ecdf/{col_name}.png')
        plt.close()


    def qq_plot(self, df_or_col:pd.DataFrame, df_imputed_col:pd.DataFrame, col_name:str):

        df_or = pd.DataFrame(df_or_col.dropna())
        df_imputed = pd.DataFrame(df_imputed_col)

        fig, axes = plt.subplots(1, 2, figsize=(15, 10))

        # before: distribution + null indicator
        stats.probplot(df_or[col_name].dropna(), dist='norm', plot=axes[0])
        axes[0].set_title(f'{col_name} - BEFORE (nulls: {df_or[col_name].isna().mean():.1%})')
        
        # after KNN imputation
        stats.probplot(df_imputed[col_name], dist='norm', plot=axes[1])
        axes[1].set_title(f'{col_name} - AFTER KNN')

        plt.title(f'QQ plot:{col_name}')
        plt.tight_layout()
        plt.savefig(f'/Users/okarasevic1/Documents/HomeCreditDefaults/fig/qq/{col_name}.png')
        plt.close()