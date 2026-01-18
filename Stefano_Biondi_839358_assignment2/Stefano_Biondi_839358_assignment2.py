import pickle
from matplotlib import pyplot as plt
import numpy as np
from keras import optimizers, regularizers
from keras.utils import np_utils
from keras.layers import Input, Dense, LeakyReLU, Dropout
from keras.models import Model, Sequential, load_model
from keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

def metrics_best(path, X_val, Y_true):
    best_model = load_model(path)   
    Y_pred = best_model.predict(X_val)
    print(confusion_matrix(Y_true, 16 + np.argmax(Y_pred, axis=1)))
    print(classification_report(Y_true, 16 + np.argmax(Y_pred, axis=1)))
    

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

def plot11clusters(X, title, vtitle):
  plt.figure()
  colors = ['navy', 'turquoise', 'darkorange','blue','green','red','cyan','magenta','yellow','black','fuchsia']
  lw = 2

  for color, i, target_name in zip(colors, [16,17,18,19,20,21,22,23,24,25,26], ['P','Q','R','S','T','U','V','W','X','Y','Z']):
      plt.scatter(X[y_train == i, 0], X[y_train == i, 1], color=color, alpha=1., lw=lw,
                  label=target_name)
  plt.legend(loc='best', shadow=False, scatterpoints=1)
  plt.title(title)  
  plt.xlabel(vtitle + "1")
  plt.ylabel(vtitle + "2")
  plt.show()

def plot_loss(history):
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('model train vs validation loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['train', 'validation'], loc='upper right')
    plt.show()

def plot_first_n(x,n,decoded):    
    plt.figure(figsize=(20, 4))
    for i in range(n):       
        # original
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(x[i].reshape(28, 28))
        plt.gray()
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        # reconstruction
        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(decoded[i].reshape(28, 28))
        plt.gray()
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)
    plt.show()

def create_autoencoder_1layer(n_input,enc_dim,enc_activation,dec_activation,optimizer, loss):
    input_img = Input(shape=(n_input,))
    encoded = Dense(enc_dim, activation=enc_activation)(input_img)
    decoded = Dense(n_input, activation=dec_activation)(encoded)
    autoencoder = Model(input_img, decoded)
    encoder = Model(input_img, encoded)
    encoded_input = Input(shape=(enc_dim,))
    decoder_layer = autoencoder.layers[-1]
    decoder = Model(encoded_input, decoder_layer(encoded_input))
    autoencoder.compile(optimizer=optimizer, loss=loss) 
    return encoder, decoder, autoencoder


def es1(X_train, X_val, y_train, y_true):
    #Preprocessing y
    encoder_y = LabelEncoder()
    encoder_y.fit(y_train)
    y_train = encoder_y.transform(y_train).astype(np.int32)
    y_train = np_utils.to_categorical(y_train)
    y_val = encoder_y.transform(y_true).astype(np.int32)
    y_val = np_utils.to_categorical(y_val)

    #Model
    dims = X_train.shape[1]
    nb_classes = y_train.shape[1]

    model = Sequential()
    model.add(Dense(1024, input_shape=(dims,), kernel_regularizer=regularizers.l1(0.0001), activation = "relu"))
    # model.add(LeakyReLU(alpha=0.3))
    model.add(Dropout(0.4))
    model.add(Dense(1024, activation = "relu"))
    # model.add(LeakyReLU(alpha=0.3))
    model.add(Dropout(0.4))
    model.add(Dense(256, activation = "relu"))
    # model.add(LeakyReLU(alpha=0.3))
    model.add(Dropout(0.4))
    model.add(Dense(nb_classes, activation = "softmax"))

    sgd = optimizers.SGD(learning_rate=0.05, momentum=0.9, nesterov=False)
    RMSprop = optimizers.RMSprop(learning_rate=0.001, rho=0.9)
    adam = optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, amsgrad=False)


    model.compile(optimizer=sgd, loss='categorical_crossentropy',metrics=['accuracy'])
        
    #Early Stop e Saving best Model
    filepath="C:\\Models\\weights.best.hdf5"
    checkpoint = ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    early_stopping = EarlyStopping(monitor='val_loss', min_delta=0, patience=15, verbose=0, mode='min')
    callbacks_list = [checkpoint, early_stopping]

    n_epochs = 200
    network_history = model.fit(X_train, y_train, batch_size=512, epochs=n_epochs, callbacks=callbacks_list, verbose=1, validation_data=(X_val, y_val))

    #Evaluation
    path = 'C:\\Models\\weights.best.hdf5'
    metrics_best(path,X_val,y_true)
    plot(network_history)


def es2(X_train, X_val):
    encoder, decoder, autoencoder = create_autoencoder_1layer(n_input=784,enc_dim=32,enc_activation='relu',
                                                dec_activation='sigmoid',optimizer='adadelta', loss='binary_crossentropy')
    autoencoder.summary()
    early_stopping = EarlyStopping(monitor='val_loss', min_delta=0, patience=2, verbose=0, mode='min')
    history = autoencoder.fit(X_train, X_train,epochs=1000,batch_size=256,shuffle=True, callbacks=[early_stopping],
                                                validation_data=(X_val, X_val))

    encoder.save('C:\\Models\\encoder.h5')
    decoder.save('C:\\Models\\decoder.h5')
    autoencoder.save('C:\\Models\\autoencoder.h5')

    plot_loss(history)

    #Plot first 10, original and after encoding/decoding
    encoded_imgs = encoder.predict(X_train)
    decoded_imgs = decoder.predict(encoded_imgs)
    plot_first_n(x=X_train,n=10, decoded = decoded_imgs)

    #2D Visualization thanks t_SNE
    #per visualizzare la non perdita di informazione nell'encoding è stato utilizzato l'algoritmo t-SNE per
    #diminuire da 32 a 2 la dimensione dell'input. Visualizzando in 2 dimensioni lo scatterplot categorizzato
    #si può notare come i dati siano clusterizzati a prova del fatto che, anche se si è persa dell'informazione
    #nella fase di encoding/decoding, l'informazione principale è rimasta intatta.
    X_embedded = TSNE(n_components=2).fit_transform(encoded_imgs)
    plot11clusters(X_embedded,'Letter Clusters: 784 to 2 dimension','Encoded-TSNE')

    return encoded_imgs, encoder.predict(X_val)


def es3(X_train, X_val, y_train, y_true):
    #Preprocessing y
    encoder_y = LabelEncoder()
    encoder_y.fit(y_train)
    y_train = encoder_y.transform(y_train).astype(np.int32)
    y_train = np_utils.to_categorical(y_train)
    y_val = encoder_y.transform(y_true).astype(np.int32)
    y_val = np_utils.to_categorical(y_val)

    #Model
    dims = X_train.shape[1]
    nb_classes = y_train.shape[1]

    model = Sequential()
    model.add(Dense(64, input_shape=(dims,), activation = "relu"))
    model.add(Dense(64, activation = "relu"))
    model.add(Dense(nb_classes, activation = "softmax"))

    sgd = optimizers.SGD(learning_rate=0.05, momentum=0.0, nesterov=False)

    model.compile(optimizer=sgd, loss='categorical_crossentropy',metrics=['accuracy'])
        
    #Early Stop e Saving best Model
    filepath="C:\\Models\\weights.best.es3.hdf5"
    checkpoint = ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    early_stopping = EarlyStopping(monitor='val_loss', min_delta=0, patience=15, verbose=0, mode='min')
    callbacks_list = [checkpoint, early_stopping]

    n_epochs = 500
    network_history = model.fit(X_train, y_train, batch_size=256, epochs=n_epochs, callbacks=callbacks_list, verbose=1, validation_data=(X_val, y_val))

    #Evaluation
    path = 'C:\\Models\\weights.best.es3.hdf5'
    metrics_best(path,X_val,y_true)
    plot(network_history)


if __name__ ==  '__main__':

    #Load Data
    X_train = pickle.load(open("x_train.obj","rb")) # 14000 x 28 x 28
    y_train = pickle.load(open("y_train.obj","rb")) # 14000

    #Reshape data
    X_train = X_train.astype('float32') / 255.
    X_train = X_train.reshape((len(X_train), np.prod(X_train.shape[1:]))) # 14000 x 784

    #Check distribution
    unique_elements, counts_elements = np.unique(y_train, return_counts=True)
    print(np.asarray((unique_elements, counts_elements/y_train.shape)))

    #Stratified Sampling
    X_train, X_val, y_train, y_true = train_test_split(X_train, y_train,test_size=0.20, random_state=42, stratify=y_train)


    #es. 1
    es1(X_train, X_val, y_train, y_true)
    #es. 2
    X_train_enc, X_val_enc = es2(X_train, X_val)
    #es. 3
    es3(X_train_enc, X_val_enc, y_train, y_true)



