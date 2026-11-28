import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/training_history.csv")

for loss in ["loss", "recon", "kl"]:
    plt.figure()
    plt.plot(df["epoch"], df["train_" + loss], label="Training")
    plt.plot(df["epoch"], df["val_" + loss], label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel(loss)
    plt.title(loss.upper())
    plt.legend()
    plt.grid()
    plt.savefig(f"results/{loss}_curve.png")
    plt.close()