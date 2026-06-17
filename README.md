# Hotel Booking Cancellation Predictor

A supervised machine learning pipeline that predicts hotel booking cancellations using a **Decision Tree Classifier**, achieving **80.1% accuracy** and an **F1-score of 0.73**.

---

## Project Overview

Hotel booking cancellations have a significant impact on revenue and planning. This project builds an interpretable ML model to identify the key factors that drive cancellations, using the publicly available `hotel_bookings` dataset (~119,000 records across City and Resort hotels).

The pipeline covers:
1. Data loading and exploration
2. Missing value handling and inconsistency removal
3. Outlier detection and removal (IQR method)
4. Feature engineering — binning, encoding, and scaling
5. Feature selection via correlation analysis
6. Decision Tree Classifier training and evaluation
7. Feature importance analysis

---

## Repository Structure

```
hotel-booking-cancellation-predictor/
│
├── hotel_booking_cancellation_predictor.ipynb   # Full ML pipeline notebook
└── README.md                                    # Project documentation
```

---

## Dataset

This project uses the [Hotel Booking Demand dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand), which contains booking records for a City Hotel and a Resort Hotel.

> **The dataset is not included in this repository.** Download `hotel_bookings.csv` and update `DATASET_PATH` in the notebook's **Load Data** cell to point to your local copy.

| Feature | Details |
|---------|---------|
| Records | ~119,000 bookings |
| Target | `is_canceled` (binary: 0 = not canceled, 1 = canceled) |
| Features | 32 columns including lead time, deposit type, market segment, ADR, room type, etc. |

---

## Preprocessing Steps

| Step | Action |
|------|--------|
| Missing values | `children` → 0, `country` → "Unknown", `agent` → 0 (direct booking) |
| Inconsistencies | Removed zero-guest bookings (180 rows) and zero-night stays (645 rows) |
| Outliers | IQR-based removal of extreme ADR (>210) and lead time (>375 days) |
| Type conversion | Categorical, integer, and float types applied appropriately |

---

## Feature Engineering

- **Binning**: `lead_time` and `adr` binned into ordered categories
- **Encoding**: One-hot encoding for nominal features, ordinal encoding for binned features
- **Scaling**: StandardScaler applied to all numeric columns
- **Feature selection**: Top 16 features selected based on correlation with `is_canceled`

---

## Model & Results

| Model | Test Accuracy | F1-Score |
|-------|--------------|----------|
| Decision Tree Classifier | **80.1%** | **0.73** |

**Top predictive features:**
1. `lead_time` (0.29) — longer lead times → higher cancellation risk
2. `adr` (0.28) — pricing influences commitment
3. `deposit_type_Non Refund` (0.24) — non-refundable bookings cancel most

---

## Getting Started

### Prerequisites
- Python 3.10+
- Conda or a virtual environment

### Installation

```bash
conda create -n hotel_env python=3.10
conda activate hotel_env

pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Running the Notebook

```bash
jupyter notebook hotel_booking_cancellation_predictor.ipynb
```

Update `DATASET_PATH` in the **Load Data** cell to point to your local `hotel_bookings.csv`.

---

## Key Libraries

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading and manipulation |
| `scikit-learn` | Model training, splitting, and evaluation |
| `matplotlib / seaborn` | Visualisations and EDA |
| `numpy` | Numerical operations |

---

## Author

**Omar Eissa**  
Data-Driven AI Coursework — Assignment 1
