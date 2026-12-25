from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def main():
    rng = np.random.default_rng(42)
    epochs = np.arange(1, 21)
    train_loss = 2.5 * np.exp(-0.15 * epochs) + rng.normal(0, 0.04, len(epochs))
    val_loss = 2.8 * np.exp(-0.12 * epochs) + rng.normal(0, 0.07, len(epochs))
    train_acc = 1 - 0.9 * np.exp(-0.2 * epochs) + rng.normal(0, 0.008, len(epochs))
    val_acc = 1 - 0.95 * np.exp(-0.18 * epochs) + rng.normal(0, 0.012, len(epochs))

    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, marker="o", label="Train loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Validation loss")
    axes[0].set(title="Training and Validation Loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, train_acc, marker="o", label="Train accuracy")
    axes[1].plot(epochs, val_acc, marker="s", label="Validation accuracy")
    axes[1].set(title="Training and Validation Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "training_dashboard.png", dpi=150)
    plt.close(fig)
    print("Final train accuracy:", round(float(train_acc[-1]), 3))
    print("Final validation accuracy:", round(float(val_acc[-1]), 3))
    print("Saved:", out / "training_dashboard.png")

if __name__ == "__main__":
    main()
