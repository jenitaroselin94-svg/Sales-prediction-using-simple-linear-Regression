# SALES PREDICTION USING LINEAR REGRESSION

## Project Overview

Sales Prediction Using Linear Regression is a Machine Learning project that predicts the sales amount of a retail store using historical sales data.

Sales prediction is an important application of Machine Learning in the retail industry. Businesses use previous sales records to identify sales patterns and estimate future sales. These predictions help organizations make better business decisions, manage inventory, understand customer demand and improve business strategies.

In this project, a **Linear Regression Algorithm** is implemented using Python to predict sales based on numerical features from the Superstore retail dataset.

The model uses important features such as Quantity, Discount, Order Year and Order Month to predict the Sales amount.

The project is developed using Python libraries such as Pandas, NumPy, Matplotlib and Scikit-learn.

## Objectives

The main objectives of this project are:

- To understand and explore a retail sales dataset.
- To load and process the dataset using Pandas.
- To identify suitable numerical input features.
- To select Sales as the target variable.
- To convert order dates into numerical features.
- To divide the dataset into training and testing sets.
- To implement a Linear Regression model.
- To predict sales using the trained model.
- To evaluate model performance using MAE and R² Score.
- To visualize actual sales and predicted sales.

## Dataset Description

**Dataset Name:** Superstore Dataset Final

**Dataset Source:** Kaggle

**Dataset Link:**  
https://www.kaggle.com/datasets/vivek468/superstore-dataset-final

The Superstore dataset contains retail transaction information, including customer details, product information, order dates, sales, quantity, discount and profit.

### Important Dataset Attributes

| Attribute | Description |
|---|---|
| Row ID | Unique record identifier |
| Order Date | Date when the order was placed |
| Region | Sales region |
| Category | Product category |
| Quantity | Number of products purchased |
| Discount | Discount provided to customers |
| Profit | Profit earned from sales |
| Sales | Total sales amount |

### Input Features

The following features are selected for prediction:

1. Quantity
2. Discount
3. Order Year
4. Order Month

**Target Variable:** Sales

The model learns the relationship between these input features and the sales amount.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Machine Learning model |
| Linear Regression | Sales prediction algorithm |
| Jupyter Notebook | Project development |
| Google Colab | Cloud-based execution |
| VS Code | Code editing and execution |
| GitHub | Project hosting and version control |

## Algorithm Used – Linear Regression

Linear Regression is a supervised Machine Learning algorithm used to predict continuous numerical values.

It identifies the relationship between independent variables (input features) and a dependent variable (target).

The general mathematical equation is:

**Y = b₀ + b₁X₁ + b₂X₂ + ... + bnXn**

Where:

- Y = Predicted Sales
- X₁, X₂, Xn = Input features
- b₀ = Intercept
- b₁, b₂ = Model coefficients

In this project, Linear Regression learns how Quantity, Discount, Order Year and Order Month are related to Sales.

After training, the model uses these relationships to predict sales values for new or testing records.

## Project Methodology

The project follows these steps:

1. Dataset Loading – Load the Superstore CSV file using Pandas.
2. Data Exploration – Examine the dataset, columns, data types and missing values.
3. Data Preprocessing – Convert Order Date into datetime format.
4. Feature Engineering – Extract Order Year and Order Month.
5. Feature Selection – Select Quantity, Discount, Order Year and Order Month.
6. Target Selection – Select Sales as the target variable.
7. Data Splitting – Divide the dataset into 80% training data and 20% testing data.
8. Model Training – Train the Linear Regression algorithm.
9. Prediction – Predict sales values using testing data.
10. Evaluation – Calculate MAE and R² Score.
11. Visualization – Compare actual sales with predicted sales using a scatter plot.

## Installation and Requirements

### Step 1 – Install Python

Download and install Python from:

https://www.python.org/downloads/

### Step 2 – Install Jupyter Notebook

Jupyter Notebook installation guide:

https://www.geeksforgeeks.org/installation-guide/install-jupyter-notebook-in-windows/

### Step 3 – Install Required Libraries

Open the terminal or command prompt and execute:

```bash
pip install pandas numpy scikit-learn matplotlib
```

Alternatively, install all the required packages inside Jupyter Notebook:

```python
!pip install pandas numpy scikit-learn matplotlib
```

## Project Structure

```text
Sales-Prediction-Using-Linear-Regression/
│
├── Sample - Superstore.csv
│
├── Sales_Prediction.ipynb
│
├── README.md
│
└── requirements.txt
```

**File Description:**

- `Sample - Superstore.csv` – Retail sales dataset.
- `Sales_Prediction.ipynb` – Jupyter Notebook containing the complete implementation.
- `README.md` – Project documentation.
- `requirements.txt` – Required Python libraries.

## Implementation – Complete Python Code

### Step 1 – Import Required Libraries

First, import the necessary Python libraries.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
```

**Explanation:**

- Pandas is used to load and manipulate the dataset.
- NumPy supports numerical operations.
- Matplotlib is used to create graphs.
- train_test_split divides the dataset into training and testing data.
- LinearRegression is used to create the prediction model.
- mean_absolute_error and r2_score evaluate the model.

### Step 2 – Load the Dataset

Load the Superstore CSV dataset using Pandas.

```python
from google.colab import files

uploaded = files.upload()

df = pd.read_csv(
    'Sample - Superstore.csv',
    encoding='latin-1'
)

print(df.head())
```

**Explanation:**

- `files.upload()` allows the user to upload the CSV file in Google Colab.
- `pd.read_csv()` reads the dataset.
- `df.head()` displays the first five records.

### Step 3 – Explore the Dataset

Understand the dataset structure and check for missing values.

```python
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Information:")
print(df.info())
```

**Explanation:**

- `df.shape` displays the number of rows and columns.
- `df.columns` displays all column names.
- `df.isnull().sum()` checks missing values.
- `df.info()` displays column data types and dataset information.

### Step 4 – Select Input Features and Target Variable

Convert the Order Date column into datetime format and extract the year and month.

```python
df['Order Date'] = pd.to_datetime(df['Order Date'])

df['Order Year'] = df['Order Date'].dt.year

df['Order Month'] = df['Order Date'].dt.month

X = df[['Quantity', 'Discount',
        'Order Year', 'Order Month']]

y = df['Sales']

print("Input Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())
```

**Explanation:**

- Order Date is converted into datetime format.
- Order Year extracts the year from the order date.
- Order Month extracts the month from the order date.
- X contains the input features.
- y contains the target variable Sales.

### Step 5 – Split the Dataset

Divide the dataset into training and testing data.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
```

**Explanation:**

- 80% of the data is used for training.
- 20% of the data is used for testing.
- random_state=42 ensures reproducible splitting.

### Step 6 – Train the Linear Regression Model

Create and train the Linear Regression model.

```python
model = LinearRegression()

model.fit(X_train, y_train)

print("Model Training Completed!")
```

**Explanation:**

- `LinearRegression()` creates the model.
- `model.fit()` trains the model using the training dataset.
- The model learns the relationship between input features and sales.

### Step 7 – Predict Sales

Use the trained model to predict sales values.

```python
y_pred = model.predict(X_test)

results = pd.DataFrame({
    'Actual Sales': y_test.values,
    'Predicted Sales': y_pred
})

print(results.head(10))
```

**Explanation:**

- `model.predict()` generates predicted sales values.
- Actual Sales represents the original sales values.
- Predicted Sales represents the values estimated by the model.
- The DataFrame compares both values.

### Step 8 – Evaluate the Model

Evaluate the performance of the model using MAE and R² Score.

```python
mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)

print("R2 Score:", r2)
```

**Explanation:**

**Mean Absolute Error (MAE):**

MAE measures the average absolute difference between actual sales and predicted sales.

A lower MAE indicates that the predictions are closer to the actual values.

**R² Score:**

R² Score measures how well the model explains the variation in the target variable.

A score closer to 1 generally indicates a better fit.

### Step 9 – Visualize Actual vs Predicted Sales

Create a scatter plot to compare actual sales with predicted sales.

```python
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")

plt.ylabel("Predicted Sales")

plt.title("Actual Sales vs Predicted Sales")

plt.show()
```

**Explanation:**

- The X-axis represents actual sales.
- The Y-axis represents predicted sales.
- Each point represents a comparison between actual and predicted sales.
- Points closer to the diagonal relationship indicate more accurate predictions.

## Example – Sales Prediction

Consider the following example input:

| Feature | Example Value |
|---|---:|
| Quantity | 5 |
| Discount | 0.10 |
| Order Year | 2024 |
| Order Month | 6 |

The model uses these input values to estimate the sales amount.

### Example Prediction Code

After training the model, use the following code to predict sales for a new record.

```python
new_data = pd.DataFrame({
    'Quantity': [5],
    'Discount': [0.10],
    'Order Year': [2024],
    'Order Month': [6]
})

predicted_sales = model.predict(new_data)

print("Predicted Sales:", predicted_sales[0])
```

**Explanation:**

The input contains:

- Quantity = 5
- Discount = 10%
- Order Year = 2024
- Order Month = June

The trained Linear Regression model processes these values and returns an estimated sales amount.

**Note:** The actual predicted amount depends on the dataset and the trained model. It should not be assumed in advance.

## Model Evaluation Metrics

The model performance is evaluated using two important metrics.

| Metric | Description |
|---|---|
| MAE | Measures the average prediction error |
| R² Score | Measures how well the model explains sales variation |

### Understanding the Results

- Lower MAE indicates smaller prediction errors.
- Higher R² Score generally indicates a better model fit.
- R² Score closer to 1 indicates that the model explains more variation in sales.
- A negative R² Score indicates that the model performs worse than a simple mean-based prediction on the test data.

The actual evaluation values are generated after executing the notebook.

## Expected Outcome

After successful execution, the project produces:

1. Loaded Superstore retail dataset.
2. Dataset information and missing value details.
3. Selected numerical input features.
4. Training and testing datasets.
5. Trained Linear Regression model.
6. Predicted sales values.
7. Actual versus predicted sales comparison.
8. Mean Absolute Error (MAE).
9. R² Score.
10. Actual versus predicted sales visualization.

The project demonstrates how historical retail data can be used to estimate sales through Machine Learning.

## Applications

Sales prediction can be useful in several business areas:

- Retail Sales Forecasting
- Inventory Management
- Business Planning
- Demand Estimation
- Sales Performance Analysis
- Revenue Planning
- Decision Making

## Advantages

- Easy to understand and implement.
- Uses historical sales information.
- Helps estimate sales values.
- Supports business planning.
- Uses simple and widely available Python libraries.
- Provides measurable model evaluation results.

## Limitations

- Linear Regression assumes a linear relationship between input features and the target.
- Prediction accuracy depends on the quality of the dataset.
- Unexpected market changes may affect sales.
- Limited input features may reduce prediction accuracy.
- The model may not capture complex sales patterns.

## Future Enhancements

This project can be improved in the future by:

- Using more input features such as Region and Category.
- Applying data preprocessing techniques.
- Comparing Linear Regression with Random Forest Regression and Decision Tree Regression.
- Improving prediction accuracy through feature engineering.
- Developing an interactive sales prediction application using Streamlit.
- Creating a sales forecasting dashboard.
- Using larger datasets for better analysis.

## Conclusion

Sales Prediction Using Linear Regression demonstrates the application of Machine Learning in the retail industry.

In this project, the Superstore retail dataset is used to train a Linear Regression model. Important numerical features such as Quantity, Discount, Order Year and Order Month are selected to predict Sales.

The dataset is divided into training and testing sets. The model is trained using training data and tested using unseen data. Its performance is evaluated using Mean Absolute Error and R² Score.

The project provides practical knowledge of data loading, data exploration, feature selection, model training, prediction, evaluation and visualization using Python.

Overall, this project explains how Machine Learning can help businesses understand sales patterns and make better decisions.


## References

1. Kaggle – Superstore Dataset Final  
   https://www.kaggle.com/datasets/vivek468/superstore-dataset-final

2. Scikit-learn – Linear Regression  
   https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html

3. Pandas Documentation  
   https://pandas.pydata.org/docs/

4. NumPy Documentation  
   https://numpy.org/doc/

5. Matplotlib Documentation  
   https://matplotlib.org/stable/

6. Jupyter Notebook Installation Guide  
   https://www.geeksforgeeks.org/installation-guide/install-jupyter-notebook-in-windows/

---

**Project Title:** Sales Prediction Using Linear Regression

**Domain:** Machine Learning

**Programming Language:** Python

**Algorithm:** Linear Regression

**Dataset:** Superstore Dataset Final

**Platform:** Jupyter Notebook / Google Colab / VS Code
