import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import classification_report, confusion_matrix

from datasets import (
    get_dataset_choice,
    load_selected_dataset,
    preprocess_original_data
)
from enhancement import create_enhanced_dataset
from model_utils import create_cnn_model, train_model, evaluate_model


# =========================
# 1. Create folders
# =========================
os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)
os.makedirs("outputs/dashboards", exist_ok=True)


# =========================
# 2. Set random seed
# =========================
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)


# =========================
# 3. Plot helpers
# =========================
def save_sample_images(X_train, y_train, class_names, dataset_name):
    plt.figure(figsize=(10, 10))
    max_images = min(16, len(X_train))

    for i in range(max_images):
        plt.subplot(4, 4, i + 1)

        if len(X_train.shape) == 3:
            plt.imshow(X_train[i], cmap='gray')
        else:
            plt.imshow(X_train[i])

        label = y_train[i] if np.isscalar(y_train[i]) else y_train[i][0]
        plt.title(class_names[int(label)])
        plt.axis('off')

    plt.tight_layout()
    plt.savefig(f"outputs/plots/{dataset_name}_sample_images.png")
    plt.close()


def save_original_vs_enhanced(X_train_raw, X_train_enhanced, dataset_name):
    plt.figure(figsize=(10, 5))
    max_images = min(5, len(X_train_raw))

    for i in range(max_images):
        plt.subplot(2, 5, i + 1)

        if len(X_train_raw.shape) == 3:
            plt.imshow(X_train_raw[i], cmap='gray')
        else:
            plt.imshow(X_train_raw[i])

        plt.title("Original")
        plt.axis('off')

        plt.subplot(2, 5, i + 6)
        if len(X_train_enhanced.shape) == 4 and X_train_enhanced.shape[-1] == 1:
            plt.imshow(
                X_train_enhanced[i].reshape(
                    X_train_enhanced.shape[1],
                    X_train_enhanced.shape[2]
                ),
                cmap='gray'
            )
        else:
            plt.imshow(X_train_enhanced[i])

        plt.title("Enhanced")
        plt.axis('off')

    plt.tight_layout()
    plt.savefig(f"outputs/plots/{dataset_name}_original_vs_enhanced.png")
    plt.close()


def save_confusion_matrix(cm, class_names, title, save_path, cmap_style):
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap=cmap_style,
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def save_accuracy_curve(history, title, save_path):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def save_loss_curve(history, title, save_path):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def create_dashboard(
    dataset_name,
    acc_original,
    acc_enhanced,
    history_original,
    history_enhanced,
    cm_original,
    cm_enhanced,
    X_train_raw,
    X_train_enhanced
):
    fig = plt.figure(figsize=(22, 16))

    # 1. Original accuracy
    ax1 = plt.subplot(3, 3, 1)
    ax1.plot(history_original.history['accuracy'], label='Train')
    ax1.plot(history_original.history['val_accuracy'], label='Val')
    ax1.set_title('Original Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()

    # 2. Enhanced accuracy
    ax2 = plt.subplot(3, 3, 2)
    ax2.plot(history_enhanced.history['accuracy'], label='Train')
    ax2.plot(history_enhanced.history['val_accuracy'], label='Val')
    ax2.set_title('Enhanced Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()

    # 3. Original loss
    ax3 = plt.subplot(3, 3, 3)
    ax3.plot(history_original.history['loss'], label='Train')
    ax3.plot(history_original.history['val_loss'], label='Val')
    ax3.set_title('Original Loss')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Loss')
    ax3.legend()

    # 4. Enhanced loss
    ax4 = plt.subplot(3, 3, 4)
    ax4.plot(history_enhanced.history['loss'], label='Train')
    ax4.plot(history_enhanced.history['val_loss'], label='Val')
    ax4.set_title('Enhanced Loss')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Loss')
    ax4.legend()

    # 5. Original confusion matrix
    ax5 = plt.subplot(3, 3, 5)
    sns.heatmap(cm_original, annot=False, fmt='d', cmap='Blues', cbar=False, ax=ax5)
    ax5.set_title('Original Confusion Matrix')
    ax5.set_xlabel('Predicted')
    ax5.set_ylabel('Actual')

    # 6. Enhanced confusion matrix
    ax6 = plt.subplot(3, 3, 6)
    sns.heatmap(cm_enhanced, annot=False, fmt='d', cmap='Greens', cbar=False, ax=ax6)
    ax6.set_title('Enhanced Confusion Matrix')
    ax6.set_xlabel('Predicted')
    ax6.set_ylabel('Actual')

    # 7. Original vs Enhanced sample images
    ax7 = plt.subplot(3, 3, 7)
    ax7.axis('off')
    ax7.set_title('Original vs Enhanced Samples')

    if len(X_train_raw.shape) == 3:
        original_img = X_train_raw[0]
        enhanced_img = X_train_enhanced[0].reshape(
            X_train_enhanced.shape[1], X_train_enhanced.shape[2]
        )
        combined = np.hstack((original_img, np.ones((original_img.shape[0], 5)) * 255, enhanced_img))
        ax7.imshow(combined, cmap='gray')
    else:
        original_img = X_train_raw[0]
        enhanced_img = X_train_enhanced[0]
        spacer = np.ones((original_img.shape[0], 5, original_img.shape[2]))
        combined = np.hstack((original_img, spacer, enhanced_img))
        ax7.imshow(combined)

    # 8. Accuracy comparison bar chart
    ax8 = plt.subplot(3, 3, 8)
    bars = ['Original', 'Enhanced']
    values = [acc_original, acc_enhanced]
    ax8.bar(bars, values)
    ax8.set_title('Final Accuracy Comparison')
    ax8.set_ylabel('Accuracy')
    ax8.set_ylim(min(values) - 0.02, 1.0)

    # 9. Summary box
    ax9 = plt.subplot(3, 3, 9)
    summary = (
        f"Dataset: {dataset_name}\n\n"
        f"Original Accuracy: {acc_original:.4f}\n"
        f"Enhanced Accuracy: {acc_enhanced:.4f}\n\n"
    )

    if acc_enhanced > acc_original:
        summary += "Conclusion:\nEnhanced images performed better."
    elif acc_enhanced < acc_original:
        summary += "Conclusion:\nOriginal images performed better."
    else:
        summary += "Conclusion:\nBoth gave same performance."

    ax9.axis('off')
    ax9.text(0.05, 0.5, summary, fontsize=14)

    plt.tight_layout()
    plt.savefig(f"outputs/dashboards/{dataset_name}_dashboard.png")
    plt.show()
    plt.close()


# =========================
# 4. Main flow
# =========================
def main():
    print("\n===== MULTI-DATASET IMAGE CLASSIFICATION SYSTEM =====")

    choice, dataset_name = get_dataset_choice()

    print(f"\nLoading dataset: {dataset_name}")
    X_train_raw, y_train, X_test_raw, y_test, class_names, dataset_name = load_selected_dataset(choice)

    print("Training data shape:", X_train_raw.shape)
    print("Testing data shape:", X_test_raw.shape)

    save_sample_images(X_train_raw, y_train, class_names, dataset_name)

    X_train_original, X_test_original, y_train_cat, y_test_cat, input_shape = preprocess_original_data(
        X_train_raw, X_test_raw, y_train, y_test, dataset_name
    )

    X_train_enhanced, X_test_enhanced = create_enhanced_dataset(
        X_train_raw, X_test_raw, dataset_name
    )

    save_original_vs_enhanced(X_train_raw, X_train_enhanced, dataset_name)

    print("\nTraining model on ORIGINAL dataset...\n")
    model_original = create_cnn_model(input_shape)
    history_original = train_model(
        model_original,
        X_train_original,
        y_train_cat,
        f"outputs/models/{dataset_name}_best_original_model.keras"
    )

    print("\nTraining model on ENHANCED dataset...\n")
    model_enhanced = create_cnn_model(input_shape)
    history_enhanced = train_model(
        model_enhanced,
        X_train_enhanced,
        y_train_cat,
        f"outputs/models/{dataset_name}_best_enhanced_model.keras"
    )

    loss_original, acc_original = evaluate_model(model_original, X_test_original, y_test_cat)
    loss_enhanced, acc_enhanced = evaluate_model(model_enhanced, X_test_enhanced, y_test_cat)

    print(f"\nOriginal Test Accuracy : {acc_original:.4f}")
    print(f"Enhanced Test Accuracy: {acc_enhanced:.4f}")

    y_pred_original = np.argmax(model_original.predict(X_test_original), axis=1)
    y_pred_enhanced = np.argmax(model_enhanced.predict(X_test_enhanced), axis=1)

    y_true = y_test.flatten() if len(y_test.shape) > 1 else y_test

    print("\nClassification Report - Original Images")
    print(classification_report(y_true, y_pred_original, target_names=class_names))

    print("\nClassification Report - Enhanced Images")
    print(classification_report(y_true, y_pred_enhanced, target_names=class_names))

    cm_original = confusion_matrix(y_true, y_pred_original)
    cm_enhanced = confusion_matrix(y_true, y_pred_enhanced)

    save_confusion_matrix(
        cm_original,
        class_names,
        f"Confusion Matrix - Original - {dataset_name}",
        f"outputs/plots/{dataset_name}_confusion_matrix_original.png",
        "Blues"
    )

    save_confusion_matrix(
        cm_enhanced,
        class_names,
        f"Confusion Matrix - Enhanced - {dataset_name}",
        f"outputs/plots/{dataset_name}_confusion_matrix_enhanced.png",
        "Greens"
    )

    save_accuracy_curve(
        history_original,
        f"Accuracy Curve - Original - {dataset_name}",
        f"outputs/plots/{dataset_name}_accuracy_original.png"
    )

    save_accuracy_curve(
        history_enhanced,
        f"Accuracy Curve - Enhanced - {dataset_name}",
        f"outputs/plots/{dataset_name}_accuracy_enhanced.png"
    )

    save_loss_curve(
        history_original,
        f"Loss Curve - Original - {dataset_name}",
        f"outputs/plots/{dataset_name}_loss_original.png"
    )

    save_loss_curve(
        history_enhanced,
        f"Loss Curve - Enhanced - {dataset_name}",
        f"outputs/plots/{dataset_name}_loss_enhanced.png"
    )

    create_dashboard(
        dataset_name,
        acc_original,
        acc_enhanced,
        history_original,
        history_enhanced,
        cm_original,
        cm_enhanced,
        X_train_raw,
        X_train_enhanced
    )

    with open(f"outputs/{dataset_name}_final_results.txt", "w") as f:
        f.write("Final Comparison Results\n")
        f.write("========================\n")
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Original Accuracy : {acc_original:.4f}\n")
        f.write(f"Enhanced Accuracy: {acc_enhanced:.4f}\n\n")

        if acc_enhanced > acc_original:
            f.write("Conclusion: Enhanced images improved CNN performance.\n")
        elif acc_enhanced < acc_original:
            f.write("Conclusion: Original images performed better than enhanced images.\n")
        else:
            f.write("Conclusion: Both datasets gave the same performance.\n")

    print("\n===== FINAL COMPARISON =====")
    print(f"Dataset Selected : {dataset_name}")
    print(f"Original Accuracy : {acc_original:.4f}")
    print(f"Enhanced Accuracy: {acc_enhanced:.4f}")

    if acc_enhanced > acc_original:
        print("Conclusion: Enhanced images improved CNN performance.")
    elif acc_enhanced < acc_original:
        print("Conclusion: Original images performed better than enhanced images.")
    else:
        print("Conclusion: Both datasets gave same performance.")

    print("\nAll outputs saved successfully.")
    print("Check:")
    print("- outputs/plots")
    print("- outputs/models")
    print("- outputs/dashboards")


if __name__ == "__main__":
    main()