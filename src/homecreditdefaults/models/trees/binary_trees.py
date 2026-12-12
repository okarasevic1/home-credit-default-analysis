import pandas as pd
import numpy as np
import lightgbm
import xgboost

import sklearn.metrics as metrics

import matplotlib.pyplot as plt
from pathlib import Path
import joblib

import os
from dotenv import load_dotenv
from pathlib import Path


load_dotenv()

HOME_DIR = Path(__file__).parents[4]
MODEL_PATH = HOME_DIR / os.getenv('MODELS_PATH', 'src/homecreditdefaults/models/weights')

EVAL_PATH = Path(__file__).parents[2] / os.getenv('EVAL_PATH', 'eval')
REPORTS_EVAL = EVAL_PATH / 'reports'
FIGS_EVAL = EVAL_PATH / 'figs'

pl = [EVAL_PATH, REPORTS_EVAL, FIGS_EVAL]
for p in pl:
    if not p.exists():
        p.mkdir(parents=True, exist_ok=True)

class Tree:
    def __init__(self, 
            model:lightgbm.Booster|xgboost.Booster, 
            train_set:tuple|list, validation_set:tuple|list,
            test_set:tuple|list, model_name:str
        ):
        
        self.model_name = model_name
        self.model = model

        if self.model_name == 'XGBoost':
            self.test_X = xgboost.DMatrix(train_set[0])
            self.test_Y = train_set[1]
        else:
            self.test_X, self.test_Y = test_set

    def prediction(self) -> tuple[np.ndarray, np.ndarray]:
        # probability
        self.predicted_probability = self.model.predict(self.test_X)
        # labels
        self.predicted_labels = np.around(self.predicted_probability)

        return self.predicted_probability, self.predicted_labels


    def evaluation(self):
        # calculate metrics
        f1_result = metrics.f1_score(self.test_Y, self.predicted_labels)
        precision_result = metrics.precision_score(self.test_Y, self.predicted_labels)
        recall_result = metrics.recall_score(self.test_Y, self.predicted_labels)
        auc_score = metrics.roc_auc_score(self.test_Y, self.predicted_probability)
        accuracy = metrics.accuracy_score(self.test_Y, self.predicted_labels, normalize=True)

        # output logging path
        report_path = REPORTS_EVAL
        m = {
            'F1 Score':f1_result,
            'ROC AUC': auc_score,
            'Recall': recall_result,
            'Precision': precision_result,
            'Accuracy': accuracy
        }
        log_text = f'{self.model_name} Classification: \n'
        for label, value in m.items():
            log_text += f'{label}: {value}\n'

        print('--' * 30)
        print(f'{self.model_name} Evaluation:\n')
        print(log_text)

        with open(str(report_path / f'{self.model_name}_report.txt'), 'w') as f:
            f.write(log_text)

        # ROC curve visulization
        fig, ax = plt.subplots(figsize=(14,8))
        metrics.RocCurveDisplay\
            .from_predictions(
                self.test_Y, self.predicted_probability, ax=ax, name='ROC Curve'
            )
        plt.legend()
        plt.title(f'{self.model_name} AUC ROC')
        plt.tight_layout()
        plt.savefig(FIGS_EVAL / f'roc_curve_{self.model_name}.png', dpi=1200)

        # Confusion matrix visualization
        fig.clear()
        fig, ax = plt.subplots(figsize=(14,8))
        metrics.ConfusionMatrixDisplay\
            .from_predictions(
                self.test_Y, self.predicted_labels, 
                display_labels=['Paid out', 'Default'], ax=ax
            )
        plt.legend()
        plt.title(f'{self.model_name} Confusion Matrix')
        plt.tight_layout()
        plt.savefig(FIGS_EVAL / f'confusion_matrix_{self.model_name}.png', dpi=1200)


class DataClassification_LGDT(Tree):            
    def __init__(self, 
                 model_file_name:str, 
                 train_set:tuple|list, validation_set:tuple|list,
                 test_set:tuple|list
                ):

        self.pp = MODEL_PATH / model_file_name

        # data
        self.train_dataset = lightgbm.Dataset(
            train_set[0], label=train_set[1]
        )
        self.val_dataset = lightgbm.Dataset(
            validation_set[0], label=validation_set[1], reference=self.train_dataset
        )
        self.test_X, self.test_Y = test_set

        # model
        self.model = self.model_initialization()
        super().__init__(self.model, train_set, validation_set, test_set, 'LightGBM')


    def model_initialization(self,):
        model_path = self.pp

        if not model_path.exists():
            print('The model is in training phase, it might take a few minutes')
            params = joblib.load(str(model_path.parent / 'lightgbm_parameters.pkl'))

            # train model
            lgbm = lightgbm.train(
                params=params, 
                train_set=self.train_dataset, valid_sets=self.val_dataset,
                callbacks=[lightgbm.early_stopping(100)]
            )

            # save 
            lgbm.save_model(model_path)
            return lgbm

        # load existed model
        lgbm = lightgbm.Booster(model_file=model_path)
        return lgbm

    

class DataClassification_XGB(Tree):
    def __init__(self, 
                 model_file_name:str, 
                 train_set:tuple|list, validation_set:tuple|list,
                 test_set:tuple|list
                ):

        self.pp = MODEL_PATH / model_file_name

        # data
        self.train_X, self.train_Y = train_set
        self.val_X, self.val_Y = validation_set
        self.test_X, self.test_Y = test_set

        self.model = self.model_initialization()
        super().__init__(self.model, train_set, validation_set, test_set, 'XGBoost')

    def model_initialization(self,) -> xgboost.XGBClassifier:
        model_path = self.pp
        if not model_path.exists():
            print('The model is in training phase, it might take a few minutes')
            params = joblib.load(str(model_path.parent / 'xgboost_parameters.pkl'))

            D_train = xgboost.DMatrix(self.train_X, self.train_Y)
            D_valid = xgboost.DMatrix(self.val_X, self.val_Y)
            early_stopping = xgboost.callback.EarlyStopping(rounds=50, save_best=True)

            # train model
            xgb = xgboost.train(
                params=params, dtrain=D_train,
                num_boost_round=500,
                evals=[(D_train, 'Train'), (D_valid, 'Valid')],
                callbacks=[early_stopping]
            )
            # save 
            xgb.save_model(str(model_path))
            return xgb

        # load existed model
        xgb = xgboost.Booster(model_file=model_path)
        return xgb