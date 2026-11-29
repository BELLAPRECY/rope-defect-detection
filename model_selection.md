# Final Model Selection

The final VAE and PCA configurations were selected using validation data before evaluating the test dataset.

- VAE latent dimension: 32
- VAE anomaly score: Reconstruction error
- PCA components: 128
- Primary selection metric: Defect vs Clean AUROC
- VAE validation AUROC: 0.8631
- PCA validation AUROC: 0.7598

Reconstruction error was selected over KL divergence and negative ELBO because it achieved the highest Defect vs Clean validation AUROC.

The 128-component PCA configuration was selected because it achieved the highest Defect vs Clean validation AUROC among the evaluated PCA configurations.

All model configurations and scoring methods are frozen before final test evaluation. No further hyperparameter tuning will be performed using test data.