# Customer Segmentation & Anomaly Detection

A comprehensive data science workflow performing customer segmentation and outlier detection on retail mall customer data. This project explores demographic and behavioral features using unsupervised learning algorithms to uncover distinct customer groups and detect potential anomalies.

---

## 📌 Project Overview

Understanding customer demographics and purchasing habits is crucial for targeted marketing and customer relationship management. This repository demonstrates an end-to-end unsupervised machine learning pipeline to:
1. **Preprocess & Scale Data:** Handle features including Age, Annual Income, and Spending Score.
2. **Segment Customers:** Apply multiple clustering techniques to group customers based on spending patterns.
3. **Detect Anomalies:** Identify outlier data points that diverge significantly from regular spending behaviors.

---

## 🛠️ Machine Learning Workflow

### 1. Exploratory Data Analysis (EDA) & Data Cleaning
* Checked for missing values and duplicated records.
* Visualized distributions for **Age**, **Annual Income**, and **Spending Score**.
* Computed feature correlations via Seaborn heatmaps and pair-scatter plots.

### 2. Feature Preprocessing
* Standardized numerical features using `StandardScaler` to ensure zero mean and unit variance for distance-based algorithms.
* Experimented with subset features (`Annual Income` vs. `Spending Score`) and full numerical feature sets (`Age`, `Annual Income`, `Spending Score`).

### 3. Clustering Algorithms
* **K-Means Clustering:**
  * Determined optimal clusters ($K=5$) using the **Elbow Method** (WCSS / Inertia).
  * Extracted cluster centroids to identify spending archetypes.
* **Principal Component Analysis (PCA):**
  * Reduced 3D feature space down to 2 principal components (PC1, PC2) for enhanced visual interpretability.
* **Hierarchical Agglomerative Clustering:**
  * Visualized hierarchical relationships using **Dendrograms** with Ward's linkage.
  * Partitioned data into 5 distinct groups matching K-Means boundaries.
* **DBSCAN (Density-Based Spatial Clustering):**
  * Discovered high-density clusters while separating low-density noise points ($eps=0.5$, $min\_samples=5$).

### 4. Anomaly & Outlier Detection
Evaluated and compared outlier detection techniques using a $5\%$ contamination threshold:
* **Isolation Forest**
* **Local Outlier Factor (LOF)**
* **One-Class SVM**

---

## 📊 Dataset Information

* **Source:** [Kaggle Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
* **Records:** 200 customers
* **Features:**
  * `CustomerID`: Unique customer identifier (dropped during analysis)
  * `Gender`: Categorical (`Male`, `Female`)
  * `Age`: Continuous numerical integer
  * `Annual Income (k$)`: Continuous numerical integer
  * `Spending Score (1-100)`: Continuous numerical score assigned based on customer behavior

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed along with the following packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy kagglehub
