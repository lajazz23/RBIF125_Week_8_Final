# RBIF 125 Final Project: Detecting Thermally Ablated Tissue from Ultrasound Echo Decorrelation in Rabbits

***Can a convolutional neural network (CNN) use ultrasound echo decorrelation maps to distinguish thermally ablated tissue from viable tissue in rabbit livers with VX2 tumors, and does it perform better than a simpler baseline model using TTC-stained tissue photos as the ground truth?***

## Overview

The goal of this project is to see whether a CNN can identify patterns in these decorrelation maps that help distinguish treated from untreated tissue. I also compare the CNN with a simpler logistic regression model to see whether deep learning provides any improvement over using average decorrelation values.

The analysis follows these steps:

1. Load the raw ultrasound echo (IQ) data for each ablation trial.

2. Calculate three decorrelation maps per trial: the average sham recording, the average across all therapy cycles, and the last therapy cycle.

3. Create ground-truth labels from the TTC-stained tissue photos, using pale tissue as an indicator of treatment, and approximately align them with the ultrasound window.

4. Divide the decorrelation maps into overlapping 16 × 16 pixel patches with three input channels, and label each patch as treated or untreated based on the TTC photo.

5. Train and evaluate a CNN using 5-fold GroupKFold cross-validation, holding out entire animals in each fold. Compare its performance with a logistic regression baseline using the average decorrelation values from each patch.

6. Evaluate both models using ROC-AUC, accuracy, precision, recall, and F1-score, with bootstrap confidence intervals for the AUC results.


## Data

Dataset link: https://scholar.uc.edu/concern/datasets/gt54kp39g

Download the dataset and place the files in one folder. The notebook used a folder named rabbit_data. For each trial, the notebook expects:

<trial>_data.mat: Raw ultrasound IQ data, including the tissue window mask.

<trial>_TTCsection.png: Photo of the TTC-stained liver section.

The TTC photo filename must match the corresponding data filename, with a single underscore between the trial identifier and TTCsection. If the filenames do not match, the notebook will not find the corresponding photo and the trial will be skipped during label generation.

The dataset contains 20 ablation trials from 8 rabbits: 8 bulk ablation trials and 12 HIFU trials. Only 19 trials had matching TTC photos and were included in the label-based analysis.

## Setup

This project was ran directly in Google COLAB, but I include instructions for local running as well. In colab, I used the T4 GPU and had the dataset stored in my Drive.

First create and activate the environment:

```bash
conda env create -f environment.yml
conda activate rabbit
```

Then start Jupyter:

```bash
jupyter notebook rbif125_final.ipynb
```

## Summary of Results

In the notebook the results finds 20 trials with photos, 3,813 patches (51.5% treated). Furthermore:

- Therapy decorrelation was higher than sham in 19 of 20 trials (paired Wilcoxon p = 5.7e-06), so there is a heating signal.
- On out-of-distribution data the CNN reached an AUC of about 0.49 (95% CI 0.41 to 0.57) and the logistic regression baseline about 0.46 (95% CI 0.36 to 0.58). Sine both are about chance level the difference between them was not significant (p = 0.58).
- The CNN overfits, shown in the figures. The training loss keeps falling while validation loss rises after a few epochs.

Some likely reasons are the small number of animals, the approximate alignment of the photos to the ultrasound window, and labels made from a brightness threshold.

## References

- Abbass et al. (2019). Dataset and paper describing the controlled ultrasound ablation of rabbit liver and VX2 tumor, using echo decorrelation imaging.
- Mast, T. D. (curator). *Image-guided, controlled ultrasound ablation of rabbit liver and VX2 tumor*. University of Cincinnati. https://scholar.uc.edu/concern/datasets/gt54kp39g