import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import os
import seaborn as sns
import keras
from keras.models import Model, Sequential
from keras.layers import Dense, Flatten
from keras.preprocessing import image as kimage
from keras.applications.vgg16 import VGG16, preprocess_input
import tensorflow as tf
import skimage
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score
from sklearn import svm
from sklearn.utils import shuffle 
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

train = []
test = []
train_labels = []
test_labels = []

lista = ["beaver","brontosaurus","camera","cannon","ceiling_fan"]
fold = ["train_copy/", "test_copy/"]
 
for j in fold:
    for i in range(len(lista)):
        path = "C:/Users/stefa/OneDrive/Uni/AML/Settimana 4/Assignment 4/101_ObjectCategories_split/"+j+lista[i]+"/"
        Class=os.listdir(path)
        for a in Class:
          image = Image.open(path+a)
          imResize = image.resize((224,224), Image.ANTIALIAS)
          if (j == "train_copy/"):
              train.append(np.asarray(imResize))
              train_labels.append(str(lista[i]))
          else:
              test.append(np.asarray(imResize))
              test_labels.append(str(lista[i]))
X_train = train
y_train = train_labels
X_test = test
y_test = test_labels

unique_elements, counts_elements = np.unique(y_train, return_counts=True)
print(np.asarray((unique_elements, counts_elements/np.array(y_train).shape)))

def add_3d(x):
  l = []
  for i in x:
    if i.shape == (224,224): 
      img2 = np.stack((i,i,i), axis = -1)
      l.append(img2)
    else:
      l.append(i)
  return np.asarray(l)
X_train = add_3d(X_train)
X_test = add_3d(X_test)



X_train, y_train = shuffle(X_train, y_train,random_state = 40)
X_test, y_test = shuffle(X_test, y_test, random_state = 40)


pre_processing = kimage.ImageDataGenerator(preprocessing_function = keras.applications.vgg16.preprocess_input) 


encoder = LabelEncoder()
encoder.fit(y_train)
y_train = encoder.transform(y_train)
dummy_y = keras.utils.np_utils.to_categorical(y_train)
y_test = encoder.transform(y_test)
dummy_val = keras.utils.np_utils.to_categorical(y_test)

                         
model = VGG16(input_shape = (224, 224, 3),
                 weights='imagenet',
                 include_top=False,
                 pooling = 'avg')
#model0.summary()
#model = Sequential()
#model.add(Model(model0.input, model0.layers[-10].output))
#model.add(Flatten()) 


generator_train = pre_processing.flow(X_train, dummy_y)
generator_test = pre_processing.flow(X_test, dummy_val)


X_train=generator_train.x[generator_train.index_array].reshape(generator_train.x[generator_train.index_array].shape[1],generator_train.x[generator_train.index_array].shape[2], generator_train.x[generator_train.index_array].shape[3],generator_train.x[generator_train.index_array].shape[4])
X_test=generator_test.x[generator_test.index_array].reshape(generator_test.x[generator_test.index_array].shape[1],generator_test.x[generator_test.index_array].shape[2],generator_test.x[generator_test.index_array].shape[3],generator_test.x[generator_test.index_array].shape[4])
y_train=generator_train.y[generator_train.index_array].reshape(generator_train.y[generator_train.index_array].shape[1],5)
y_test=generator_test.y[generator_test.index_array].reshape(generator_test.y[generator_test.index_array].shape[1],5)


features = model.predict(X_train, batch_size = 2)
features_test = model.predict(X_test, batch_size = 2)



mms = MinMaxScaler()
x_train = mms.fit_transform(features)
x_test = mms.transform(features_test)



pca = PCA(0.95) 
x_train_pca = pca.fit_transform(x_train)
x_test_pca = pca.transform(x_test)


clf = GradientBoostingClassifier(learning_rate= 0.1, n_estimators=100)
scores = cross_val_score(clf, x_train_pca, y_train.argmax(axis=-1), cv=10)
clf.fit(x_train_pca, y_train.argmax(axis=-1))
test_pred = clf.predict(x_test_pca)
score2 = accuracy_score(y_test.argmax(axis =-1),test_pred)
#conf = confusion_matrix(y_test.argmax(axis =-1),test_pred)
print('Gradient Boosting Accuracy CV & variance: ', scores.mean(), scores.std() * 2)
print("Gradient Boosting accuracy test: ", score2)
#print(conf)

clf = svm.LinearSVC()
scores = cross_val_score(clf, x_train_pca, y_train.argmax(axis = - 1), cv=10)
clf.fit(x_train_pca, y_train.argmax(axis=-1))
test_pred = clf.predict(x_test_pca)
score2 = accuracy_score(y_test.argmax(axis =-1),test_pred)
#conf = confusion_matrix(y_test.argmax(axis =-1),test_pred)
print('Linear SVC Accuracy & variance: ', scores.mean(), scores.std() * 2)
print("SVC accuracy test: ", score2)
#print(conf)



# w = pd.DataFrame(test_pred, columns = ["pred"])
# w['pred'] = w['pred'].map({0: 'beaver', 1: 'brontosaurus', 2 : 'camera', 3:'cannon', 4 : 'ceiling_fan'})

# for i in range(0,5):
#   print("Predicted image: " + w.pred[i])
#   plt.imshow((X_test[i]*255).astype(np.uint8))
#   plt.show()

