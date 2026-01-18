import pandas as pd
import numpy as np
import keras.backend as K
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from keras import optimizers
from keras.utils import np_utils
from keras.models import Sequential, load_model
from keras.layers import Dense, Activation, LeakyReLU
from keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE 
    


def load_data(path, train=True):
    text = pd.read_csv(path, encoding = "ISO-8859-2")
    df = pd.read_csv(path)
    X = df.values.copy()
    if train:
        np.random.shuffle(X)  
        X, labels = X[:,:-1].astype(np.float32), X[:, -1]
        return X, labels
    else:
        X = X.astype(np.float32)
        return X        
        
def preprocess_scale(X, scaler=None):
    if not scaler:  
        scaler = StandardScaler()
        scaler.fit(X)
    X = scaler.transform(X)
    return X, scaler

def preprocess_labels(labels, encoder=None, categorical=True):
    if not encoder:
        encoder = LabelEncoder()
        encoder.fit(labels)
    y = encoder.transform(labels).astype(np.int32)
    if categorical:
        y = np_utils.to_categorical(y)
    return y, encoder

def preprocess_OneHot(X,encoder=None):
    if not encoder:
        encoder = OneHotEncoder(handle_unknown='ignore')
        encoder.fit(X)
    X = encoder.transform(X).toarray()
    return X, encoder

def preprocessing(X, OH_encoder=None, scaler=None):
    X_categorical = X[:,1:4]
    X_numeric = np.delete(X,np.s_[1:4],1)    
    X_categorical, OH_encoder = preprocess_OneHot(X_categorical, OH_encoder)
    X_numeric, scaler = preprocess_scale(X_numeric, scaler)
    X = np.ndarray(shape=(X.shape[0],X_categorical.shape[1]+X_numeric.shape[1]))
    X[:,0:20] = X_numeric
    X[:,20:33] = X_categorical
    return X, OH_encoder, scaler

def plot(network_history):
    plt.figure()
    plt.plot(network_history.history['accuracy'])
    plt.plot(network_history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train','Validation'], loc='upper right')
    
    plt.figure()
    plt.plot(network_history.history['loss'])
    plt.plot(network_history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train','Validation'], loc='lower left')
    plt.show()


def metrics_best(path, X_val, Y_true):
    best_model = load_model(path)
    Y_pred = best_model.predict(X_val)
    print(confusion_matrix(Y_true, np.argmax(Y_pred, axis=1)))
    print(classification_report(Y_true, np.argmax(Y_pred, axis=1)))
    

if __name__ ==  '__main__':

      
    #Load Data
    X_train, label = load_data("C:\\Users\\stefa\\OneDrive\\Uni\\AML\\Assignment1\\train.csv", True)
    
    #Preprocessing
        #Stratified Sampling
    X_train, X_val, Y_train, Y_true = train_test_split(X_train, label,test_size=0.30, random_state=42, stratify=label)
    X_train, OH_encoder, scaler = preprocessing(X_train)
        #SMOTE Oversampling
    smt = SMOTE()
    X_train, Y_train = smt.fit_sample(X_train, Y_train)    
        #Categorical output feature
    Y_train, lab_encoder = preprocess_labels(Y_train)
        #Validation Set
    X_val,_,_ = preprocessing(X_val,OH_encoder,scaler)
    Y_val,_ = preprocess_labels(Y_true, lab_encoder)

    #Model
    dims = X_train.shape[1]
    nb_classes = Y_train.shape[1]

    model = Sequential()
    model.add(Dense(16, input_shape=(dims,), activation = "relu"))
    #model.add(LeakyReLU(alpha=0.04))
    model.add(Dense(32, activation = "relu"))
    #model.add(LeakyReLU(alpha=0.04))
    model.add(Dense(32, activation = "relu"))
    #model.add(LeakyReLU(alpha=0.04))
    model.add(Dense(16, activation = "relu"))
    #model.add(LeakyReLU(alpha=0.04))
    model.add(Dense(nb_classes, activation = "sigmoid"))

    sgd = optimizers.SGD(learning_rate=0.01, momentum=0.8, nesterov=False)
    adam = optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, amsgrad=False)
    adamax = optimizers.Adamax(learning_rate=0.002, beta_1=0.9, beta_2=0.999)
    nadam = optimizers.Nadam(learning_rate=0.002, beta_1=0.9, beta_2=0.999)

    model.compile(optimizer=sgd, loss='categorical_crossentropy',metrics=['accuracy'])
    

    filepath="Models\\weights.best.hdf5"
    checkpoint = ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    early_stopping = EarlyStopping(monitor='val_loss', min_delta=0, patience=15, verbose=0, mode='min')
    callbacks_list = [checkpoint, early_stopping]

    n_epochs = 200
    network_history = model.fit(X_train, Y_train, batch_size=1024, epochs=n_epochs, callbacks=callbacks_list, verbose=1, validation_data=(X_val, Y_val))

    #Evaluation
    path = 'C:\\Users\\stefa\\OneDrive\\Uni\\AML\\Assignment1\\Models\\weights.best.hdf5'
    metrics_best(path,X_val,Y_true)

    plot(network_history)
    

