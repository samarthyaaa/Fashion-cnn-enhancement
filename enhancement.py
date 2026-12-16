import numpy as np
import cv2


def histogram_equalization_gray(image):
    return cv2.equalizeHist(image)


def gaussian_blur(image):
    return cv2.GaussianBlur(image, (3, 3), 0)


def sharpen(image):
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])
    return cv2.filter2D(image, -1, kernel)


def enhance_grayscale_image(image):
    img = histogram_equalization_gray(image)
    img = gaussian_blur(img)
    return img


def enhance_color_image(image):
    img_yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    img = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
    img = gaussian_blur(img)
    return img


def enhance_image(image):
    if len(image.shape) == 2:
        return enhance_grayscale_image(image)
    elif len(image.shape) == 3:
        return enhance_color_image(image)
    return image


def create_enhanced_dataset(X_train_raw, X_test_raw, dataset_name):
    X_train_enhanced = np.array([enhance_image(img.astype(np.uint8)) for img in X_train_raw])
    X_test_enhanced = np.array([enhance_image(img.astype(np.uint8)) for img in X_test_raw])

    X_train_enhanced = X_train_enhanced.astype("float32") / 255.0
    X_test_enhanced = X_test_enhanced.astype("float32") / 255.0

    if dataset_name in ["Fashion-MNIST", "MNIST"]:
        X_train_enhanced = X_train_enhanced.reshape(-1, 28, 28, 1)
        X_test_enhanced = X_test_enhanced.reshape(-1, 28, 28, 1)

    return X_train_enhanced, X_test_enhanced