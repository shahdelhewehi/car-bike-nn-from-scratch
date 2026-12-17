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
    np.random.seed(42)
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
