import numpy as np
from matplotlib import pyplot as plt
from keras import optimizers, regularizers
from keras.datasets import mnist
from keras.utils import np_utils
from keras.layers import Input, Dense, LeakyReLU, Dropout, Conv2D, MaxPooling2D, Flatten
from keras.models import Model, Sequential, load_model
from keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder


def plot_first_n(x,n):    
    plt.figure(figsize=(20, 4))
    for i in range(n):       
        # original
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(x[i].reshape(28, 28))
        plt.gray()
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
    plt.show()


def metrics_best(path, X_val, Y_true):
    best_model = load_model(path)   
    Y_pred = best_model.predict(X_val)
    print(confusion_matrix(Y_true, np.argmax(Y_pred, axis=1)))
    print(classification_report(Y_true, np.argmax(Y_pred, axis=1)))
    

def plot(network_history):
    plt.figure()
    plt.plot(network_history.history['accuracy'])
    plt.plot(network_history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train','Validation'], loc='lower right')
    
    plt.figure()
    plt.plot(network_history.history['loss'])
    plt.plot(network_history.history['val_loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train','Validation'], loc='upper right')
    plt.show()


def summarize_dataset(X_train, y_train, X_test, y_test):
    #Check distribution
    unique_elements, counts_elements = np.unique(y_train, return_counts=True)
    print(np.asarray((unique_elements, counts_elements/y_train.shape)))

    #Summarize loaded dataset
    print('Train: X=%s, y=%s' % (X_train.shape, y_train.shape))
    print('Test: X=%s, y=%s' % (X_test.shape, y_test.shape))


def preprocessing(X_train, y_train):
    #Normalize data
    X_train = X_train.astype('float32') / 255.

    #Split Training Set
    X_train, X_val, y_train, y_true = train_test_split(X_train, y_train,test_size=0.20, random_state=42, stratify=y_train)

    #Add 1 dimension for fit input convulational input layer
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], X_train.shape[2], 1)
    X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], X_val.shape[2], 1)

    #Preprocessing
    encoder_y = LabelEncoder()
    encoder_y.fit(y_train)
    y_train = encoder_y.transform(y_train).astype(np.int32)
    y_train = np_utils.to_categorical(y_train)
    y_val = encoder_y.transform(y_true).astype(np.int32)
    y_val = np_utils.to_categorical(y_val)

    return X_train, y_train, X_val, y_val, y_true


def best_model_evaluation(X_val, y_true):
    path = 'C:\\Models\\weights.best.hdf5'
    metrics_best(path,X_val,y_true)
    plot(network_history)

if __name__ ==  '__main__':
    #Load data
    (X_train, y_train),(X_test, y_test) = mnist.load_data()

    #Summary
    summarize_dataset(X_train, y_train, X_test, y_test)
    plot_first_n(X_train,10)

    #Preprocessing
    X_train, y_train, X_val, y_val, y_true = preprocessing(X_train, y_train)

    #CNN Model 
    nb_classes = y_val.shape[1]
    model = Sequential()

    model.add(Conv2D(8, kernel_size =(5, 5), strides =(1, 1),  activation ='relu', input_shape=(28,28,1))) 
    model.add(MaxPooling2D(pool_size =(2, 2), strides =(2, 2))) 
    model.add(Conv2D(4, kernel_size =(5, 5), strides =(1, 1), activation ='relu')) 
    model.add(MaxPooling2D(pool_size =(2, 2))) 
    model.add(Flatten()) 
    model.add(Dropout(0.1))
    model.add(Dense(64, activation ='relu', kernel_regularizer=regularizers.l1(0.0001))) 
    model.add(Dropout(0.1))
    model.add(Dense(16, activation ='relu', kernel_regularizer=regularizers.l1(0.0001))) 
    model.add(Dropout(0.1))

    model.add(Dense(nb_classes, activation ='softmax')) 

    sgd = optimizers.SGD(learning_rate=0.05, momentum=0.99, nesterov=False)
    RMSprop = optimizers.RMSprop(learning_rate=0.001, rho=0.9)
    adam = optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, amsgrad=False)

        #Training the model 
    model.compile(optimizer=adam, loss='categorical_crossentropy',metrics=['accuracy'])

        #Summary and counting the parameters
    model.summary()

        #Early Stop e Saving best Model
    filepath="C:\\Models\\weights.best.hdf5"
    checkpoint = ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    early_stopping = EarlyStopping(monitor='val_loss', min_delta=0, patience=15, verbose=0, mode='min')
    callbacks_list = [checkpoint, early_stopping]

    n_epochs = 200
    network_history = model.fit(X_train, y_train, batch_size=1024, epochs=n_epochs, callbacks=callbacks_list, verbose=1, validation_data=(X_val, y_val))

    #Evaluation of the test set used in the training 
    best_model_evaluation(X_val, y_true)

    #Evaluation of the test set provided by Keras
    X_test = X_test.astype('float32') / 255.
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], X_test.shape[2], 1)
    best_model_evaluation(X_test, y_test)

