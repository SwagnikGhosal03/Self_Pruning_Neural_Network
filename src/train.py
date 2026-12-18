
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

from src.autodiff import Tensor
from src.model import MLP
from src.losses import cross_entropy
from src.optimizers import Adam

# 1. LOAD DATASET

def load_dataset(folder_path):

    folder = Path(folder_path)

    images = []
    labels = []

    for file_path in sorted(folder.iterdir()):

        if not file_path.is_file():
            continue

        label = int(file_path.stem.split("_")[0])

        image = Image.open(file_path).convert("L")
        image = image.resize((28, 28))

        image_array = np.asarray(image, dtype=np.float32)
        image_array = image_array.reshape(-1)
        image_array = image_array / 255.0

        images.append(image_array)
        labels.append(label)

    if not images:
        raise ValueError(f"No images found in {folder_path}")

    return (
        np.array(images, dtype=np.float32),
        np.array(labels, dtype=np.int64)
    )

# 2. EVALUATE MODEL

def evaluate(model, X, y, batch_size):

    total_loss = 0.0
    correct = 0

    for start in range(0, len(X), batch_size):

        end = start + batch_size

        X_batch = X[start:end]
        y_batch = y[start:end]

        targets = np.eye(10, dtype=np.float32)[y_batch]

        logits = model.forward(Tensor(X_batch))

        loss = cross_entropy(logits, targets)

        total_loss += float(loss.data) * len(X_batch)

        predictions = np.argmax(logits.data, axis=1)
        correct += np.sum(predictions == y_batch)

    average_loss = total_loss / len(X)
    accuracy = correct / len(X)

    return average_loss, accuracy

# 3. TRAINING LOOP

def train():

    # Load the dataset
    X, y = load_dataset("data/train")

    print("Dataset loaded:", X.shape)

    # Shuffle and split into training and validation sets
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(X))

    split_index = int(0.8 * len(X))

    train_indices = indices[:split_index]
    val_indices = indices[split_index:]

    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))

    # Create model and optimizer
    model = MLP(
        input_size=784,
        hidden_size=128,
        output_size=10
    )
    masks = [
    model.layer1.weight_mask,
    None,  # Layer 1 bias is not masked
    model.layer2.weight_mask,
    None   # Layer 2 bias is not masked
]
    optimizer = Adam(
        model.parameters(),
        learning_rate=0.001,
        masks=masks
    )

    # Training configuration
    epochs = 10
    batch_size = 128

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": []
    }

    # Start training
    for epoch in range(epochs):

        # Shuffle training data every epoch
        shuffled_indices = rng.permutation(len(X_train))

        epoch_loss = 0.0

        for start in range(0, len(X_train), batch_size):

            batch_indices = shuffled_indices[start:start + batch_size]

            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]

            targets = np.eye(10, dtype=np.float32)[y_batch]

            optimizer.zero_grad()

            logits = model.forward(Tensor(X_batch))

            loss = cross_entropy(logits, targets)

            loss.backward()

            optimizer.step()

            epoch_loss += float(loss.data) * len(X_batch)

        train_loss = epoch_loss / len(X_train)

        val_loss, val_accuracy = evaluate(
            model, X_val, y_val, batch_size
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy * 100:.2f}%"
        )

    Path("results").mkdir(exist_ok=True)

    np.savetxt(
        "results/training_history.csv",
        np.column_stack([
            history["train_loss"],
            history["val_loss"],
            history["val_accuracy"]
        ]),
        delimiter=",",
        header="train_loss,val_loss,val_accuracy",
        comments=""
    )

    # Plot learning curves
    epoch_range=range(1,epochs+1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epoch_range,history["train_loss"], label="Training Loss")
    axes[0].plot(epoch_range,history["val_loss"], label="Validation Loss")
    axes[0].set_title("Loss vs Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(epoch_range)
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epoch_range,
        np.array(history["val_accuracy"]) * 100,
        label="Validation Accuracy"
    )
    axes[1].set_title("Validation Accuracy vs Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xticks(epoch_range)
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("results/learning_curve.png")
    plt.show()

    print("\nTraining completed.")
    print("Learning curve saved in results/")

    np.savez(
        "results/model_weights.npz",
        layer1_weights=model.layer1.weights.data,
        layer1_bias=model.layer1.bias.data,
        layer2_weights=model.layer2.weights.data,
        layer2_bias=model.layer2.bias.data,
        layer1_mask=model.layer1.weight_mask,
        layer2_mask=model.layer2.weight_mask
    )

    print("Model weights saved in results/model_weights.npz")


    return model


if __name__ == "__main__":
    trained_model = train()
