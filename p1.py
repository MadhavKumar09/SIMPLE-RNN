import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb

max_features = 1000

imdb.load_data()

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=max_features)   

print(f"Training data shape: {len(X_train)}, Training labels shape: {len(y_train)}")
print(f"Testing data shape: {len(X_test)}, Testing labels shape: {len(y_test)}")
X= np.concatenate((X_train, X_test), axis=0)
y= np.concatenate((y_train, y_test), axis=0)

split_index = int(0.8 * len(X))
X_train= X[:split_index]
y_train= y[:split_index]
X_test= X[split_index:]
y_test= y[split_index:] 

print("Training samples:", len(X_train))
print("Training samples:", len(X_test))

print(X_train[0])
print(y_train[0])

from tensorflow.keras.preprocessing.sequence import pad_sequences
maxlen = 200
X_train = pad_sequences(X_train, maxlen=maxlen)
X_test = pad_sequences(X_test, maxlen=maxlen)
print( X_train.shape)
print(X_test.shape)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, Dropout

model = Sequential()
model.add(Embedding(input_dim=max_features, output_dim=128))
model.add(SimpleRNN(units=128 , activation='tanh'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

from tensorflow.keras.callbacks import EarlyStopping
early_stopping = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
history = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_split=0.2, callbacks=[early_stopping])

import matplotlib.pyplot as plt

accuracy = history.history['accuracy']
val_accuracy = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs = range(1, len(accuracy) + 1)
plt.figure(figsize=(7, 4))

plt.plot(epochs, accuracy, color='blue', label='Training accuracy')
plt.plot(epochs, val_accuracy, color='green', marker='s', label='Validation accuracy')

plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()
plt.figure(figsize=(7, 4))

plt.plot(epochs, loss, color='blue', marker='o', label='Training loss')
plt.plot(epochs, val_loss, color='green', marker='s', label='Validation loss')

plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

model.save("simple_rnn_imdb_model.h5")

from tensorflow.keras.models import load_model
model = load_model("simple_rnn_imdb_model.h5")
model.summary()

test_loss, test_accuracy = model.evaluate(X_test, y_test)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")    

sample_reviews = X_test[1]
print(sample_reviews)

print(len(sample_reviews))

len(sample_reviews.reshape(1, -1))
prediction = model.predict(sample_reviews.reshape(1, -1))
print(prediction)

sentiment = "Positive" if prediction[0][0] >= 0.5 else "Negative"
print(f"Predicted Sentiment: {sentiment}") 
print(f"Predicted score: {prediction[0][0]:}")

print(f"Actual label: {'Positive' if y_test[0]==1 else 'Negative'}")





