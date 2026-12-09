
# Rope Defect Detection Using a Variational Autoencoder

## 1. Project Overview

This project was developed as part of the MSc selection task for the CAPE Robotics Lab at the University of Cape Town (UCT).

Synthetic fibre ropes are widely used in offshore and lifting operations. Detecting damage early is important for preventing rope failure and improving operational safety.

Since labelled examples of rope damage are relatively scarce, this project investigates an unsupervised anomaly detection approach using a convolutional Variational Autoencoder (VAE).

The VAE learns the appearance of non-defective rope patches and identifies potential defects through reconstruction error. Principal Component Analysis (PCA) is used as a linear reconstruction-based baseline.


### Key Results

| Test comparison | VAE AUROC | PCA AUROC |
|---|---:|---:|
| Defect vs All | 0.9414 | 0.9203 |
| Defect vs Healthy | 0.9987 | 0.9982 |
| Defect vs Clean | 0.8167 | 0.7505 |

The VAE outperformed the PCA baseline across all three
comparisons, with the largest improvement in distinguishing
defective patches from clean patches.

![Test ROC curves](results/test_roc_curves.png)

## 2. Dataset

The dataset is provided by CAPE Robotics Lab:

https://github.com/caperobotics/rope-patches-data

The dataset contains rectified RGB rope patches of size 128 x 64 pixels.

Three patch categories are considered:

- Healthy: patches extracted from undamaged rope images.
- Clean: non-defective patches extracted from damaged rope images.
- Defect: patches containing annotated core-out damage.

The training split contains healthy and clean patches only.

The validation split is used for model selection and anomaly score selection. The test split is reserved for final evaluation and failure analysis.

The dataset is not included in this repository.

### Dataset preparation

Download the dataset from the official repository and place the extracted data directory in the project root.

The expected directory structure is:

    rope-defect-detection/
    |-- data/
    |   |-- train/
    |   |-- val/
    |   |-- test/
    |   |-- test_full_images/
    |-- rope_vae/
    |-- checkpoints/
    |-- results/
    |-- requirements.txt
    |-- score.py
    |-- README.md

Each dataset split should retain its original images, masks where provided, and labels.csv file.

The images are already rectified. No additional rectification is performed.

## 3. Installation

The dependency versions were verified in the original Windows
experimental environment using pip check. Compatibility with
other operating systems has not been independently verified.

The experiments were conducted using Python 3.14.6 on Windows with CPU-based PyTorch.

Create a virtual environment:

    python -m venv .venv

Activate the environment on Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

For Linux or macOS:

    source .venv/bin/activate

Install the required dependencies:

    python -m pip install -r requirements.txt

Verify the installed dependencies:

    python -m pip check

All dependency versions are fixed in requirements.txt.

## 4. VAE Architecture

The VAE was implemented using PyTorch without relying on a pre-built VAE implementation.

The architecture consists of:

- Four convolutional encoder layers.
- Separate latent mean and log-variance projections.
- A 32-dimensional latent space.
- Reparameterisation for differentiable latent sampling.
- Four transposed convolutional decoder layers.
- Sigmoid output activation.

The encoder progressively reduces the spatial dimensions while increasing the number of feature channels.

| Stage | Output dimensions |
|---|---|
| Input | 3 x 64 x 128 |
| Encoder layer 1 | 16 x 32 x 64 |
| Encoder layer 2 | 32 x 16 x 32 |
| Encoder layer 3 | 64 x 8 x 16 |
| Encoder layer 4 | 128 x 4 x 8 |
| Latent representation | 32 |
| Decoder output | 3 x 64 x 128 |

The latent variable is sampled using the reparameterisation trick:

    z = mu + exp(0.5 * logvar) * epsilon

where epsilon is sampled from a standard normal distribution.

### Training objective

The training objective combines L1 reconstruction loss and KL divergence:

    Loss = L_reconstruction + beta * L_KL

The reconstruction term is the sum of absolute pixel differences, averaged across the batch.

The KL divergence regularises the approximate posterior towards a standard normal prior.

The selected beta value is 0.1.

This is a beta-weighted VAE objective rather than the standard unweighted negative ELBO. L1 reconstruction loss corresponds to a Laplace observation model with fixed unit scale, up to an additive constant.

The reduced KL weighting allows greater emphasis on reconstruction fidelity while retaining latent-space regularisation.

## 5. Training Configuration

| Parameter | Value |
|---|---|
| Latent dimension | 32 |
| Epochs | 25 |
| Batch size | 32 |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Reconstruction loss | L1 |
| KL weight (beta) | 0.1 |
| Random seed | 42 |
| Device | CPU |
| Checkpoint selection | Minimum validation loss |

Only non-defective training patches are used to optimise the model.

Validation loss is calculated using non-defective validation patches.

The best-performing checkpoint according to validation loss is saved as:

    checkpoints/best_vae.pt

The measured VAE training time was 1225.21 seconds, approximately 20 minutes and 25 seconds.

Training times depend on hardware and software configuration.

## 6. Reproducing the Experiments


> **Note:** Training and PCA fitting overwrite the existing checkpoints. 
> Back up the submitted weights before reproducing the training experiments. 
> Retraining is not required to run the standalone scoring script.

Run the following commands from the project root.

Training and baseline fitting will regenerate the saved checkpoints and associated results.

### Step 1: Explore the dataset

    python -m rope_vae.explore

### Step 2: Visualise sample patches

    python -m rope_vae.visualize

### Step 3: Train the VAE

    python -m rope_vae.train

### Step 4: Generate training and validation loss curves

    python -m rope_vae.plot_losses

The total loss, reconstruction loss and KL divergence are plotted separately.

### Step 5: Generate validation reconstructions

    python -m rope_vae.reconstruct

### Step 6: Generate samples from the latent prior

    python -m rope_vae.sample_prior

### Step 7: Evaluate validation anomaly scores

    python -m rope_vae.evaluate_validation

### Step 8: Fit and evaluate the PCA baseline

    python -m rope_vae.pca_baseline

### Step 9: Perform final test evaluation

    python -m rope_vae.evaluate_test

### Step 10: Generate sparse anomaly heatmaps

    python -m rope_vae.heatmaps

### Step 11: Generate dense anomaly heatmaps

    python -m rope_vae.dense_heatmaps

### Step 12: Analyse the five challenging test patches

    python -m rope_vae.failure_analysis

Generated figures, numerical scores and evaluation summaries are saved in the results directory.

## 7. Anomaly Score Selection

Three anomaly scoring approaches were evaluated on the validation split:

- L1 reconstruction error.
- KL divergence.
- Monte Carlo estimate of the negative ELBO.

The validation AUROC results were:

| Anomaly score | Defect vs All | Defect vs Healthy | Defect vs Clean |
|---|---:|---:|---:|
| L1 reconstruction | 0.9775 | 0.9994 | 0.8631 |
| KL divergence | 0.7770 | 0.8460 | 0.4172 |
| Negative ELBO | 0.9773 | 0.9996 | 0.8610 |

L1 reconstruction error was selected because it achieved the highest validation AUROC for Defect vs Clean, the most challenging comparison.

The difference between L1 and negative ELBO was small, so this does not establish a statistically significant advantage.

For deterministic inference, the posterior mean is passed directly to the decoder instead of sampling a latent variable.

The anomaly score is the sum of absolute differences between the input and reconstructed RGB pixels.

Higher scores indicate greater reconstruction error and therefore greater potential abnormality.

This score is a reconstruction-based proxy for abnormality, not an estimate of the full marginal likelihood.


Further details of the experimental decisions and model
selection process are documented in
[model_selection.md](model_selection.md).

## 8. PCA Baseline

Incremental Principal Component Analysis (IncrementalPCA) was implemented using scikit-learn.

PCA was fitted exclusively on the training split.

The following component counts were evaluated on the validation split:

- 8
- 16
- 32
- 64
- 128

| PCA components | Defect vs All | Defect vs Healthy | Defect vs Clean |
|---:|---:|---:|---:|
| 8 | 0.9437 | 0.9993 | 0.6532 |
| 16 | 0.9500 | 0.9994 | 0.6922 |
| 32 | 0.9585 | 0.9998 | 0.7430 |
| 64 | 0.9577 | 0.9988 | 0.7434 |
| 128 | 0.9594 | 0.9977 | 0.7598 |

The 128-component configuration was selected based on
validation performance for Defect vs Clean.

The 128-component configuration was selected because it achieved the highest Defect vs Clean validation AUROC among the tested PCA configurations.

Both PCA and the VAE use L1 reconstruction error for anomaly scoring.

The PCA fitting time was 1666.20 seconds, approximately 27 minutes and 46 seconds.

These measured training times are implementation-specific and should not be interpreted as a general computational advantage of either method.

## 9. Final Test Results

The final test dataset contains 2579 patches:

| Category | Number of patches |
|---|---:|
| Healthy | 1400 |
| Clean | 643 |
| Defect | 536 |
| Total | 2579 |

The final test AUROC results are:

| Comparison | VAE | PCA | VAE improvement |
|---|---:|---:|---:|
| Defect vs All | 0.9414 | 0.9203 | 0.0212 |
| Defect vs Healthy | 0.9987 | 0.9982 | 0.0005 |
| Defect vs Clean | 0.8167 | 0.7505 | 0.0661 |

Differences are calculated from the unrounded scores and may differ slightly from subtraction of the displayed values.

Both models achieved near-perfect ranking separation between defective and healthy patches.

Distinguishing defective patches from clean patches was considerably more challenging because both originate from damaged rope images and may share similar visual characteristics.

The Defect vs Clean AUROC provides a more demanding assessment of the ability to distinguish actual damage from intact rope regions within damaged rope images.

The VAE outperformed PCA across all three comparisons, with the largest improvement occurring for Defect vs Clean.

Statistical significance was not established.

Model configurations and anomaly scoring methods were selected using validation data before final test evaluation.

## 10. Full-Image Anomaly Heatmaps

Two spatial anomaly visualisation approaches were investigated.

### Sparse heatmaps

Existing test patch scores were mapped onto their corresponding source images using the patch coordinates.

Overlapping scores were averaged.

The initial sparse approach achieved an average spatial coverage of approximately 26.4% across six selected images.

Uncovered regions were left uncoloured rather than assigned artificial anomaly scores.

### Dense heatmaps

Dense sliding-window evaluation was subsequently implemented using the trained VAE.

| Parameter | Value |
|---|---|
| Patch size | 128 x 64 |
| Horizontal stride | 32 pixels |
| Vertical stride | 16 pixels |
| Nominal overlap | 75% |
| Anomaly score | L1 reconstruction error |

Overlapping patch scores were averaged to generate a spatial anomaly map.

Four damaged images and two healthy images were selected using a fixed random seed.

Dense evaluation achieved 100% spatial coverage for all six selected images.

Ground-truth defect annotations are outlined in cyan on the anomaly heatmaps.

Elevated scores were observed around annotated defects. However, elevated responses also occurred in intact rope regions.

The heatmaps represent spatially aggregated patch-level anomaly scores rather than pixel-level defect segmentation predictions.

## 11. Failure Analysis

Five challenging test patches were selected for qualitative analysis:

- Three defective patches with the lowest VAE anomaly scores.
- Two non-defective patches with the highest VAE anomaly scores.

No classification threshold was selected. Therefore, these examples represent extreme ranking errors and potential false positives or false negatives.

| Patch | Category | VAE score | PCA score |
|---|---|---:|---:|
| test_01690.jpg | Defect | 610.61 | 501.70 |
| test_01565.jpg | Defect | 610.81 | 471.79 |
| test_00124.jpg | Defect | 620.73 | 501.36 |
| test_02224.jpg | Clean | 981.65 | 648.69 |
| test_00366.jpg | Clean | 980.61 | 635.81 |

The VAE reconstructs the broad rope structure but produces smoother images than the original inputs.

Small or subtle defects may contribute insufficient reconstruction error to produce a high overall anomaly score.

Conversely, intact patches containing complex fibre textures, strand boundaries and intensity variations can produce widespread reconstruction errors.

Both PCA and the VAE incorrectly ranked the two selected clean patches above the three selected defective patches.

These observations demonstrate that reconstruction difficulty does not necessarily correspond directly to physical damage.

## 12. Hidden Test Scoring

The standalone scoring script supports the required command-line interface:

    python score.py --images <folder> --out scores.csv

For example:

    python score.py --images data/test/images --out results/hidden_test_simulation.csv

The script:

- Loads the trained VAE checkpoint.
- Runs entirely on a CPU.
- Accepts rectified 128 x 64 RGB image patches.
- Uses deterministic posterior-mean reconstruction.
- Calculates L1 reconstruction anomaly scores.
- Does not require labels or masks.
- Does not perform additional rectification.
- Does not retrain the model.

The output CSV contains exactly two columns:

    file,score

Higher scores indicate more anomalous patches.

The standalone script was verified against the original test evaluation using all 2579 test patches.

The maximum absolute difference between the two sets of anomaly scores was 0.0 on the experimental machine.

## 13. Limitations and Future Work

The main limitations identified in this investigation are:

- Reconstruction error is sensitive to natural rope texture and intensity variations.
- Small defects may contribute insufficient error to the global anomaly score.
- Smooth VAE reconstructions may lose important fine-scale fibre information.
- Overlapping patch scores limit precise spatial localisation.
- Dense sliding windows may contain background regions that differ from the training patches.
- The six selected full images provide qualitative evidence rather than a comprehensive full-image performance assessment.
- No operational classification threshold was established.
- Generalisation to previously unseen defect types remains unverified.

Potential future improvements include:

- Top-k pixel reconstruction error.
- Multi-scale anomaly detection.
- Perceptual reconstruction losses.
- Rope-region masking.
- Spatially sensitive anomaly scoring.

These improvements were not evaluated or used to optimise the final test results.

## 14. Conclusion

A convolutional VAE was implemented and evaluated for unsupervised rope defect detection.

The model achieved a final test AUROC of 0.9414 for Defect vs All and 0.8167 for the more challenging Defect vs Clean comparison.

The VAE outperformed the selected PCA baseline across all three test comparisons.

Dense anomaly heatmaps demonstrated the potential for spatial defect localisation, while failure analysis revealed important limitations associated with reconstruction-based anomaly detection.

The results suggest that VAEs are a promising approach for rope inspection, but further investigation is required before practical deployment.

## 15. AI Usage Disclosure

OpenAI ChatGPT was used during this project for:

- Understanding VAE theory, reparameterisation and ELBO-related objectives.
- Assistance with Python and PyTorch implementation.
- Generating and reviewing code for training, evaluation and visualisation.
- Debugging Python scripts and PowerShell commands.
- Guidance on validation-based model and anomaly score selection.
- Assistance with PCA baseline implementation.
- Interpretation of experimental results, heatmaps and failure cases.
- Assistance with the standalone scoring script.
- Preparation of project documentation.

The experiments were executed locally, and the reported numerical results were obtained from those experiments.

## 16. Acknowledgements

The rope patch dataset and task brief were provided by CAPE Robotics Lab at the University of Cape Town.

Dataset repository:

https://github.com/caperobotics/rope-patches-data

## Final Report

The final report presents the methodology, VAE architecture,
experimental results, PCA comparison, anomaly heatmaps,
failure analysis and conclusions.


