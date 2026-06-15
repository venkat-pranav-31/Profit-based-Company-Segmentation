# NYSE Financial Fundamentals Clustering Project

This project focuses on applying unsupervised learning techniques to predict whether a company will incur a net profit or a net loss based on its financial fundamental metrics. 

---

## Project Overview

The primary goal of this project is to use **clustering algorithms** to accurately segment companies based on their financial performance. To evaluate the performance of our unsupervised models, the **Net Income** metric is converted into a binary classification target, where:
* **0** represents a **net loss**.
* **1** represents a **net profit**.

> **Why Net Income?** Net income measures a company's total profit after all expenses have been deducted from its revenues. Found on the income statement, it serves as a core indicator of a company's overall profitability.

---

## Dataset

The dataset used in this project is `fundamentals.csv`:
* **Source:** Originally from Nasdaq Financials and hosted on Kaggle.
* **Contents:** Historical metrics extracted from New York Stock Exchange (NYSE) annual SEC 10K filings spanning from 2012 to 2016.
* **Features:** Contains 79 initial columns representing popular fundamental indicators (e.g., Accounts Payable, Total Revenue, Capital Expenditures, Earnings Per Share).

---

## Requirements & Libraries

To run the notebook, you will need Python along with the following standard data science and machine learning libraries:

* **pandas** (Data manipulation and analysis)
* **numpy** (Numerical computing)
* **scikit-learn** (Data preprocessing and clustering algorithms)
* **scipy** (Hierarchical clustering and dendrogram generation)
* **matplotlib** & **seaborn** (Data visualization)

---

## Pipeline & Feature Engineering

The project follows a structured data preprocessing pipeline to prepare continuous financial indicators for clustering:

1. **Exploratory Data Analysis:** Initial inspection of null distributions and high-level distribution plots of Top 50 earners.
2. **Feature Dropping:** Non-informational and metadata columns (`Unnamed: 0`, `Ticker Symbol`, `Period Ending`) are removed. 
3. **Missing Value Handling:** Columns containing missing values are completely dropped from the feature space.
4. **Target Transformation:** `Net Income` is mapped into a binary format ($1$ if $> 0$, else $0$). The dataset contains a significant class imbalance with 1,679 profitable company records and 102 loss-making records.
5. **Log Transformation:** Features exhibiting high right-skewness (skewness threshold $> 0.75$) are normalized using a `log1p` transformation.
6. **Feature Scaling:** All remaining continuous features are normalized using `StandardScaler` to ensure uniform distance calculations during clustering.

---

## Models Evaluated

The project compares three distinct unsupervised configuration strategies with a fixed cluster count of two ($k=2$) to align with the profit/loss objective:

* **K-Means Clustering**
* **Agglomerative Hierarchical Clustering (Ward Linkage)**
* **Agglomerative Hierarchical Clustering (Complete Linkage)**

---

## Performance and Clustering Results

The models generated the following distributions when mapped against the actual ground-truth `Net Income` tracking:

### 1. K-Means Clustering
| Cluster | Net Income: Loss (0) | Net Income: Profit (1) |
| :--- | :---: | :---: |
| **Cluster 0** | 8 | 295 |
| **Cluster 1** | 94 | 1384 |

### 2. Agglomerative Clustering (Ward Linkage)
| Net Income Actual | Cluster 0 | Cluster 1 |
| :--- | :---: | :---: |
| **Loss (0)** | 13 | 89 |
| **Profit (1)** | 323 | 1356 |

### 3. Agglomerative Clustering (Complete Linkage)
| Net Income Actual | Cluster 0 | Cluster 1 |
| :--- | :---: | :---: |
| **Loss (0)** | 102 | 0 |
| **Profit (1)** | 1671 | 8 |

---

## Key Takeaways

* **Complete Linkage Agglomerative Clustering** tended to bundle almost the entire dataset into a single giant cluster (Cluster 0), leaving only 8 profitable outliers isolated in Cluster 1.
* **K-Means** and **Ward-Linkage Agglomerative Clustering** achieved a much more balanced distribution of the data, separating companies into broader tiers of financial scaling or volume, though the extreme real-world class imbalance (1679 profit vs 102 loss) creates an interesting challenge for pure unsupervised mapping.