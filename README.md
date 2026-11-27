## KNN-Heart-Disease-Lab

**Course:** Machine Learning Lab
**Topic:** K-Nearest Neighbors (KNN)

## Objective

To understand how the KNN algorithm works and to build a medical classification model in Python that predicts whether a patient has heart disease.

## Dataset

- **Source:** Heart Disease dataset from Kaggle (`heart.csv`)
- **Size:** 1025 rows and 14 columns
- **Target column:** `target` (1 = heart disease, 0 = no heart disease)
- **Input features (13):** age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
- **Missing values:** None
- **Duplicate rows:** 723 (removed during preprocessing, leaving 302 rows)

## Files in this Repository

| File | Description |
|------|-------------|
| `KNN_Heart_Disease.ipynb` | Python implementation of the lab task |
| `heart.csv` | Dataset used |
| `README.md` | Project description and answers |

## Steps Followed

1. Loaded the dataset using Pandas
2. Explored the data (first 5 rows, shape, features, target, missing values)
3. Preprocessing: removed duplicate rows
4. Selected input features (X) and target variable (y)
5. Split the data into training and testing sets (`test_size = 0.30`)
6. Applied feature scaling using `StandardScaler`
7. Built the model using `KNeighborsClassifier`
8. Trained with `fit()` and predicted with `predict()`
9. Calculated accuracy
10. Compared K = 3, 5, 7 and 9 and found the best K

## How to Run

1. Install the required libraries:
   ```
   pip install pandas scikit-learn
   ```
2. Keep `heart.csv` in the same folder as the code file.
3. Run the Python file:
   ```
   python knn_heart_disease.py
   ```
   or open the notebook in Jupyter Notebook and run all cells.

## Results

| K | Accuracy |
|---|----------|
| 3 | 73.63% |
| 5 | 78.02% |
| 7 | 82.42% |
| 9 | 82.42% |

**Best K:** 7 (tied with K = 9, both at 82.42% accuracy)

## Conceptual Questions

**1. What is KNN?**
KNN (K-Nearest Neighbors) is a simple supervised machine learning algorithm used for classification and regression. It predicts the result for a new data point by looking at the training points closest to it.

**2. How does KNN classify a new data point?**
- It calculates the distance between the new point and all training points.
- It selects the K closest points (neighbors).
- It counts the classes of these neighbors.
- The class that appears most often (majority vote) becomes the prediction.

**3. What is the role of K in KNN?**
K is the number of nearest neighbors used to make a decision. It controls how many points are checked before the class is predicted.

**4. Why is feature scaling necessary for KNN?**
KNN depends on distance. A feature with large values (like cholesterol) would dominate a feature with small values (like sex, which is 0 or 1). Scaling puts all features on a similar range so each one contributes fairly.

**5. What is Euclidean distance?**
It is the straight-line distance between two points. For points (x1, x2, ..., xn) and (y1, y2, ..., yn):

```
d = sqrt((x1 - y1)^2 + (x2 - y2)^2 + ... + (xn - yn)^2)
```

KNN uses it by default to find the nearest neighbors.

**6. How can changing K affect model predictions?**
- A small K (like 1 or 3) makes the model sensitive to noise and can cause overfitting.
- A large K makes the model too smooth and can cause underfitting.
- A medium K usually gives a good balance, which is why we compare different K values and choose the one with the best accuracy.

## Conclusion

The KNN model was able to predict heart disease with good accuracy after scaling the features. Among the tested values, K = 7 gave the best accuracy of 82.42%.
