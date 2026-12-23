# EdgePdM

Lightweight edge-AI predictive maintenance for Industrial IoT. A compact gradient-boosted tree model with physics-informed features, exported to C so it can run next to the machine instead of in the cloud.

## Results

5-fold cross-validation on the AI4I 2020 dataset (10,000 samples, 3.4% failures).

| | Random forest (best baseline) | EdgePdM |
|---|---|---|
| F1 score | 0.721 | 0.878 |
| Precision | 0.754 | 0.966 |
| Model size | 1.67 MB | 10.4 kB |

A simulation of 100 machines shows about 92.5% less network traffic than sending all data to the cloud.

## Limitations

- AI4I 2020 is a synthetic dataset.
- Recall on tool-wear failures is low (about 11%).
- Microcontroller latency is extrapolated from desktop timing, not measured on hardware.

## Run

    cd code
    pip install numpy pandas scikit-learn matplotlib
    python3 experiment.py ai4i2020.csv results

`gcc` is also required.

## Layout

- `code/` experiment script, dataset and results
- `report/` LaTeX source, figures and compiled report

## Data

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository (CC BY 4.0).
