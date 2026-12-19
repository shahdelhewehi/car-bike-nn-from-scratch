import os
import numpy as np
from PIL import Image
DATASET_PATH = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["Car", "Bike"]

def load_images():
    images, labels = [], []
    for class_index in range(len(CLASSES)):
        class_path = os.path.join(DATASET_PATH, CLASSES[class_index])
        for file_name in sorted(os.listdir(class_path)):
            try:
                img = Image.open(os.path.join(class_path, file_name))
                img = img.convert("RGBA")
                img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("L")
                img = img.resize((64, 64))
                arr = np.array(img) / 255.0
                images.append(arr.flatten())
                labels.append(class_index)
            except:
                continue
    return np.array(images), np.array(labels)

def remove_duplicates(X, y):
    unique_images = []
    unique_labels = []
    checked = {}
    duplicates = set()
    for i in range(len(X)):
        key = X[i].tobytes()
        if key in checked:
            if checked[key] != y[i]:
                duplicates.add(key)
        else:
            checked[key] = y[i]
    checked = set()
    for i in range(len(X)):
        key = X[i].tobytes()
        if key not in duplicates and key not in checked:
            checked.add(key)
            unique_images.append(X[i])
            unique_labels.append(y[i])
    return np.array(unique_images), np.array(unique_labels)

def train_val_test_split(X, y):
    train_index, val_index, test_index = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        np.random.shuffle(idx)
        n_test = int(len(idx) * 0.10)
        n_val = int(len(idx) * 0.15)
        test_index.extend(idx[:n_test])
        val_index.extend(idx[n_test:n_test + n_val])
        train_index.extend(idx[n_test + n_val:])
    np.random.shuffle(train_index)
    return (X[train_index], y[train_index], X[val_index], y[val_index],X[test_index], y[test_index])

def prepare_dataset():
    X, y = load_images()
    X, y = remove_duplicates(X, y)
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X, y)
    y_train = y_train.reshape(len(y_train), 1)
    y_val = y_val.reshape(len(y_val), 1)
    y_test = y_test.reshape(len(y_test), 1)
    return X_train, y_train, X_val, y_val, X_test, y_test

def user_input():
    num_hidden = int(input("Number of hidden layers:"))
    while num_hidden < 1:
        num_hidden = int(input("Enter a positive number:"))
    neurons = []
    for i in range(num_hidden):
        n = int(input(f"Number of neurons in hidden layer {i + 1}:"))
        while n < 1:
            n = int(input("Enter a positive number:"))
        neurons.append(n)
        
    print("Choose activation function (sigmoid=1, relu=2):")
    choice = int(input("Your choice: "))
    while choice != 1 and choice != 2:
        choice = int(input("Invalid input, enter 1 or 2:"))
    if choice == 1:
        activation = "sigmoid"
    else:
        activation = "relu"
    return num_hidden, neurons, activation

#---------Activation functions and their derivatives

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)

def cross_entropy_loss(y_true, y_pred):
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

def loss_derivative(y_true, y_pred):
    # softmax + cross-entropy: dL/dz = y_pred - y_true
    return (y_pred - y_true) / y_true.shape[0]

def one_hot(y, n_classes):
    return np.eye(n_classes)[y.flatten()]

def evaluate(X, y, weights, biases, activation):
    acts, _ = forward(X, weights, biases, activation)
    return np.mean(np.argmax(acts[-1], axis=1) == np.argmax(y, axis=1))

def predict(sample, weights, biases, activation, class_names=None):
    sample = np.array(sample).reshape(1, -1)
    acts, _ = forward(sample, weights, biases, activation)
    cls = int(np.argmax(acts[-1], axis=1)[0])
    name = class_names[cls] if class_names else cls
    print(f"Predicted class: {name}")
    return cls

def train(X_train, y_train, X_val, y_val, weights, biases,
        activation, lr=0.1, epochs=50, batch_size=64):
    n = X_train.shape[0]

    for epoch in range(epochs):
        idx = np.random.permutation(n)
        X_train, y_train = X_train[idx], y_train[idx]

        for batch_idx in np.array_split(np.arange(n), int(np.ceil(n / batch_size))):
            Xb = X_train[batch_idx]
            yb = y_train[batch_idx]

            acts, zs = forward(Xb, weights, biases, activation)
            dW, db = backward(yb, acts, zs, weights, activation)
            weights, biases = update(weights, biases, dW, db, lr)

        train_acts, _ = forward(X_train, weights, biases, activation)
        val_acts, _ = forward(X_val, weights, biases, activation)
        train_loss = cross_entropy_loss(y_train, train_acts[-1])
        val_loss = cross_entropy_loss(y_val, val_acts[-1])
        val_acc = np.mean(np.argmax(val_acts[-1], axis=1) == np.argmax(y_val, axis=1))
        if (epoch + 1) % 10 == 0 or epoch == 0:
         print(f"Epoch {epoch + 1}/{epochs} | train loss {train_loss:.4f} | "
           f"val loss {val_loss:.4f} | val acc {val_acc:.4f}")

    return weights, biases


#---------init_params + forward (feed forward)

def init_params(layer_sizes, activation):
    weights = []
    biases = []
    for i in range(len(layer_sizes) - 1):
        in_num = layer_sizes[i]
        out_num = layer_sizes[i+1]
        
        if activation == "relu":
            std = np.sqrt(2 / in_num)
        else :
            std = np.sqrt(2 / (in_num + out_num))
                
        w = np.random.randn(in_num , out_num) * std
        b = np.zeros((1 , out_num))
        weights.append(w)
        biases.append(b)
    
    return weights , biases


def forward(X , weights , biases , activation):
    a = X
    acts = [X]
    zs = []
    for i in range(len(weights)):
        z = a @ weights[i] + biases[i]
        zs.append(z)
        if i == len(weights) - 1:
            a =  softmax(z)
        elif activation == "relu":
            a = relu(z)
        else:
            a = sigmoid(z)
        acts.append(a)
            
    return acts, zs
    


#------------Back-propagation + weights update


def backward(y_true, acts, zs, weights, activation):
    dW = [None] * len(weights)
    db = [None] * len(weights)
    dZ = loss_derivative(y_true, acts[-1])

    for l in range(len(weights) - 1, -1, -1):
        dW[l] = acts[l].T @ dZ
        db[l] = np.sum(dZ, axis=0, keepdims=True)

        if l > 0:
            dA_prev = dZ @ weights[l].T
            if activation == "relu":
                dZ = dA_prev * relu_derivative(zs[l - 1])
            else:
                dZ = dA_prev * sigmoid_derivative(zs[l - 1])

    return dW, db

def update(weights, biases, dW, db, lr):
    for l in range(len(weights)):
        weights[l] -= lr * dW[l]
        biases[l] -= lr * db[l]

    return weights, biases

# ------ Main ----------
if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_dataset()
    print("Train:", X_train.shape, "Validation:", X_val.shape, "Test:", X_test.shape)
    n_classes = len(CLASSES)
    y_train = one_hot(y_train, n_classes)
    y_val = one_hot(y_val, n_classes)
    y_test = one_hot(y_test, n_classes)
    num_hidden, neurons, activation = user_input()
    if activation == "relu":
     lr = 0.01
    else:
     lr = 0.1

    layer_sizes = [X_train.shape[1]] + neurons + [n_classes]
    weights, biases = init_params(layer_sizes, activation)
    print("Test accuracy Before training:", evaluate(X_test, y_test, weights, biases, activation))
    weights, biases = train(X_train, y_train, X_val, y_val, weights, biases,activation, lr=lr, epochs=30)
    print("Test accuracy After training:", evaluate(X_test, y_test, weights, biases, activation))
    
    i = int(input(f"Choose test sample index (0 to {len(X_test) - 1}): "))
    predict(X_test[i], weights, biases, activation, class_names=CLASSES)
    print("Actual class:", CLASSES[np.argmax(y_test[i])])



