import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist, mnist, cifar10


def show_available_datasets():
    datasets = {
        1: "Fashion-MNIST",
        2: "MNIST",
        3: "CIFAR-10"
    }

    print("\nAvailable Datasets:")
    for key, value in datasets.items():
        print(f"{key}. {value}")

    return datasets


def get_dataset_choice():
    datasets = show_available_datasets()

    try:
        choice = int(input("\nEnter dataset number: ").strip())
        if choice not in datasets:
            print("Invalid choice. Defaulting to Fashion-MNIST.")
            choice = 1
    except ValueError:
        print("Invalid input. Defaulting to Fashion-MNIST.")
        choice = 1

    return choice, datasets[choice]


def load_selected_dataset(choice):
    if choice == 1:
        (X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
        class_names = [
            'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
            'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
        ]
        dataset_name = "Fashion-MNIST"

    elif choice == 2:
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        class_names = [str(i) for i in range(10)]
        dataset_name = "MNIST"

    elif choice == 3:
        (X_train, y_train), (X_test, y_test) = cifar10.load_data()
        class_names = [
            'Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
            'Dog', 'Frog', 'Horse', 'Ship', 'Truck'
        ]
        dataset_name = "CIFAR-10"

    else:
        (X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
        class_names = [
            'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
            'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
        ]
        dataset_name = "Fashion-MNIST"

    return X_train, y_train, X_test, y_test, class_names, dataset_name


def preprocess_original_data(X_train, X_test, y_train, y_test, dataset_name):
    X_train_processed = X_train.astype("float32") / 255.0
    X_test_processed = X_test.astype("float32") / 255.0

    if dataset_name in ["Fashion-MNIST", "MNIST"]:
        X_train_processed = X_train_processed.reshape(-1, 28, 28, 1)
        X_test_processed = X_test_processed.reshape(-1, 28, 28, 1)
        input_shape = (28, 28, 1)

    elif dataset_name == "CIFAR-10":
        input_shape = (32, 32, 3)

    y_train_cat = tf.keras.utils.to_categorical(y_train, 10)
    y_test_cat = tf.keras.utils.to_categorical(y_test, 10)

    return X_train_processed, X_test_processed, y_train_cat, y_test_cat, input_shape