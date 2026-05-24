# VAUTECH IT SOLUTIONS – TASK 3

**Intern:** Aman Saifi  
**Intern ID:** VT26DS010  
**Domain:** Data Science  
**Company:** VAUTECH IT SOLUTIONS  
**Mentor:** Vishal Rajbhar  

---

# Task 3: Feature Understanding & Data Transformation

## Description

Transform raw data into meaningful features for analysis. Feature transformation helps improve data quality and prepares the dataset for machine learning by converting raw data into a structured format.

For this task, the Brain Tumor dataset was used to understand important features and transform the data into a suitable format for model preparation.

---

## Objectives

- Identify important features affecting outcomes  
- Apply encoding techniques for categorical data  
- Scale or normalize numerical features  
- Prepare data for analysis and modeling  

---

## Tools Used

- Python  
- Pandas  
- Scikit-learn  
- Jupyter Notebook / VS Code  

---

## Dataset Information

**Dataset:** Brain Tumor Data  
**Format:** CSV  
**Source:** Brain Tumor Dataset (CSV file provided for analysis)

---

## Step 1: Import Required Libraries

```python
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
```

![Screenshot](images/import.png)

---

## Step 2: Load Dataset

```python
data = pd.read_csv("cleaned_brain_tumor.csv")

print(data.head())
```

![Screenshot](images/load.png)

---

## Step 3: Encode Target Variable

```python
encoder = LabelEncoder()

y = encoder.fit_transform(y)

print(y)
```

![Screenshot](images/encoding.png)

---

## Step 4: Split Dataset into Training and Testing Data

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)
```

![Screenshot](images/split.png)

---

## Step 5: Scale Features

```python
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

print(X_train)
```

![Screenshot](images/scaling.png)

---

## Conclusion

In this task, the Brain Tumor dataset was transformed and prepared for analysis and machine learning. Features and target variables were separated, categorical values were encoded, the dataset was divided into training and testing sets, and feature scaling was applied. These steps prepared the dataset for future prediction and model development.
