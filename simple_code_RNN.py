import tensorflow as tf
from tensorflow.keras import datasets, layers, models# type: ignore
from tensorflow.keras.preprocessing import sequence# type: ignore
import matplotlib.pyplot as plt

max_features = 10000   
maxlen = 200        
(x_train, y_train), (x_test, y_test) = datasets.imdb.load_data(num_words=max_features)
print(f"Train sequences: {len(x_train)}, Test sequences: {len(x_test)}")

# Pad sequences to ensure equal length
x_train = sequence.pad_sequences(x_train, maxlen=maxlen)
x_test = sequence.pad_sequences(x_test, maxlen=maxlen)

# Build a simple RNN model
model = models.Sequential([
    layers.Embedding(max_features, 32),       
    layers.SimpleRNN(32),                     
    layers.Dense(1, activation='sigmoid')     
])

# Compile the model
model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])

# Train the model
history = model.fit(x_train, y_train,epochs=5,batch_size=64,validation_split=0.2)

# Evaluate on test data
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Test accuracy: {test_acc:.4f}")

# Plot training history
plt.plot(history.history['accuracy'], label='train accuracy')
plt.plot(history.history['val_accuracy'], label='val accuracy')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
