import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib 
import os


class LogisticRegression:

    def __init__(self, df:pd.DataFrame, target_col_name:str, learning_rate:float, epochs:int):
        self.df = df.drop(labels=[target_col_name], axis=1)
        self.truth_values = df[target_col_name].astype(int)
        self.target_col_name = target_col_name
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.parameters = self._parameters_init()


    def _parameters_init(self):

        n_features = self.df.shape[1]

        # weights is just a vector with the shape (n_cols -1) of df
        weigths = np.random.rand(n_features)
        # alpha = np.sqrt(6 / n_features)
        # weigths /= alpha

        # the same is for bias
        bias = np.random.rand()
        # bias /= alpha

        parameters = {
            'weights': weigths,
            'bias': bias
        }

        return parameters


    def data_splitter(self, val_pct:float=0.1, test_pct:float=0.15):

        # selection validation samples 
        h, w = self.df.shape

        shuffled_indexes = np.arange(0, h)
        randomizer = np.random.default_rng()
        randomizer.shuffle(shuffled_indexes)

        val_size = int(val_pct * h)
        sub_df_x = self.df[:-val_size]
        sub_target = self.truth_values[:-val_size]

        val_x = self.df[-val_size:]
        val_target = self.truth_values[-val_size:]
        

        # selection test samples 
        h, w = sub_df_x.shape

        shuffled_indexes = np.arange(0, h)
        randomizer.shuffle(shuffled_indexes)

        test_size = int(test_pct * h)
        train_x = sub_df_x[:-test_size]
        train_target = sub_target[:-test_size]

        test_x = sub_df_x[-test_size:]
        test_target = sub_target[-test_size:]

        return (train_x, train_target), (val_x, val_target), (test_x, test_target)


    def classification(self, z_vec:np.ndarray):
        '''
            Sigmoid Classification
        '''
        sigmoid_vector = 1 / (1 + np.exp(-z_vec))
        return sigmoid_vector 


    def derivative_sigmoid(self, y_pred:np.ndarray):
        '''
            Derivative of Sigmoid activation function is: 
                o(z_vec)' = o(z_vec) * (1 - o(z_vec))
        '''

        d_act = y_pred * (1 - y_pred)
        return d_act



    def loss_function(self, y_pred:np.ndarray, y_true:np.ndarray):
        '''
            Binomial Log Loss function
        '''
        discrete_loss = np.where(
            y_true == 1.0,
            np.log(y_pred),
            np.log(1 - y_pred)
        )

        loss = -(discrete_loss.mean())
        return loss

    
    def derivative_loss_fn(self, y_true:np.ndarray, y_pred:np.ndarray):
        '''
            Derivative of Binomial Log Loss function
            Loss' = { -1/ŷ    if y_true = 1
                    { 1/1-ŷ   if y_true = 0
        '''

        dloss = np.where(
            y_true == 1,
            -1/y_pred,
            1/1-y_pred
        )

        return dloss
        

    def forward(self, x:np.ndarray):

        weights = self.parameters['weights']
        bias = self.parameters['bias']

        # linear calculation
        z_vec = (weights @ x) + bias
        out = self.classification(z_vec)

        return out

    def backward_propogation(self, input:np.ndarray, y_true:float, y_pred:np.ndarray):

        # ∂L/∂ŷ
        dloss = self.derivative_loss_fn(y_true, y_pred)
        # ∂ŷ/∂z
        d_prediction = self.derivative_sigmoid(y_pred)
        # ∂z/∂w -> is just input; ∂z/∂b -> just vector of ones
        # element wise mulptiplication
        dLdw = dloss * d_prediction * input
        dLdb = dloss * d_prediction * 1

        n = len(input)

        gradient_weights = dLdw / n
        gradient_bias = dLdb.sum() / n

        gradient_vector = {
            'weights': gradient_weights,
            'bias': gradient_bias
        }

        return gradient_vector


    def training(self, log_step:int=250):

        train_set, val_set, test_set = self.data_splitter()

        data_loader = DataLoader(
            train_df=train_set[0], train_label=train_set[1],
            val_df=val_set[0], val_label=val_set[0], batch_size=512
        )

        train_losses = []
        val_losses = []

        for epoch in range(self.epochs):

            epoch_train_loss = []
            epoch_val_loss = []

            for single_train_i, single_val_i in data_loader:

                # perform forward and calculate loss
                train_item, train_target = single_train_i[0].to_numpy(), single_train_i[1]
                # train_target = np.array([1, 0]) if train_target == 0 else np.array([0, 1])

                y_train_pred = self.forward(train_item)
                train_loss = self.loss_function(y_train_pred, train_target)
                epoch_train_loss.append(train_loss)

                # validation 
                val_item, val_target = single_val_i[0].to_numpy(), single_val_i[1]
                # val_target = np.array([1, 0]) if val_target == 0 else np.array([0, 1])
                
                y_val_pred = self.forward(val_item)
                val_loss = self.loss_function(y_val_pred, val_target)
                epoch_val_loss.append(val_loss)

                # update parameters of the model
                gradient_vector = self.backward_propogation(train_item, train_target, y_train_pred)
                self.parameters['weights'] -= self.learning_rate * gradient_vector['weights']
                self.parameters['bias'] -= self.learning_rate * gradient_vector['bias']

            train_losses.append(np.mean(epoch_train_loss))
            val_losses.append(np.mean(epoch_val_loss))

            if (epoch in (0, 1, 2, 3, 4, 9)) | ((epoch+1) % log_step == 0):
                print(f'Epoch: {epoch + 1}. Train Loss: {np.mean(epoch_train_loss)}; Validation Loss: {np.mean(epoch_val_loss)}')

        self.visualize(train_losses, val_losses)


    def load_parameters(self):

        path = '/Users/okarasevic1/Documents/HomeCreditDefaults/models/weights/baseline.pkl'

        if os.path.exists(path):
            self.parameters = joblib.load(path)

        else:
            self.training(250)
            joblib.dump(self.parameters, path)


    def visualize(self, train_losses:list, val_losses:list):

        x_range = np.arange(self.epochs)
        fig = plt.figure(figsize=(14,8))

        plt.plot(x_range, train_losses, lw=1, color='green', label='Train Loss')
        plt.plot(x_range, val_losses, lw=1, color='orange', label='Validation Loss')

        plt.legend()
        plt.xlabel('Epoch')
        plt.ylabel('Loss Value (L)')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('/Users/okarasevic1/Documents/HomeCreditDefaults/fig/baseline.png')
        plt.show()


    def predict(self, test_dataset:pd.DataFrame, probability_result:True):

        layer1 = test_dataset @ self.parameters['weights'] + self.parameters['bias']
        layer1 = np.array(layer1, dtype=float)
        activated_vector = self.classification(layer1)
        activated_vector = activated_vector.reshape(-1, 1)

        if not probability_result:
            activated_vector = np.around(activated_vector)

        return activated_vector


class DataLoader:

    def __init__(self, 
                 train_df:pd.DataFrame, train_label:pd.DataFrame,
                 val_df:pd.DataFrame, val_label:pd.DataFrame,
                 batch_size:int=64
                ):
        self.train_x = train_df
        self.train_label = train_label

        self.val_x = val_df
        self.val_label = val_label

        self.batch_size = batch_size


    def get_mini_batch(self):
        
        arr_index_train = np.arange(self.train_x.shape[0])
        arr_index_val = np.arange(self.val_x.shape[0])

        randomizer = np.random.default_rng()
        randomizer.shuffle(arr_index_train)
        randomizer.shuffle(arr_index_val)

        train_x_batch = self.train_x[:self.batch_size]
        train_labels_batch = self.train_label[:self.batch_size]
        val_x_batch = self.val_x[:self.batch_size]
        val_labels_batch = self.val_label[:self.batch_size]

        return (train_x_batch, train_labels_batch), (val_x_batch, val_labels_batch)


    def __iter__(self):
        self.max_iter = self.batch_size - 1
        self.train_batch, self.val_batch = self.get_mini_batch()
        return self


    def __getitem__(self, key):
        train_item = self.train_batch[0].iloc[key], self.train_batch[1].iloc[key]
        val_item = self.val_batch[0].iloc[key], self.val_batch[1].iloc[key]
        return train_item, val_item


    def __len__(self):
        return self.batch_size

    
    def __next__(self):

        if self.max_iter == -1:
            raise StopIteration

        data_items = self.__getitem__(self.max_iter)
        self.max_iter -= 1

        return data_items


