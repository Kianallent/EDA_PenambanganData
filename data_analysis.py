import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset (make sure the CSV file is available in your working directory)
df = pd.read_csv('telco_customer_churn.csv')

# 1. Data Overview
df.info()  # Check for missing values and data types
df.describe()  # Summary statistics for numerical variables

# 2. Explore the distribution of 'Churn'
sns.countplot(data=df, x='Churn', palette='Set2')
plt.title('Distribution of Churn')
plt.xlabel('Churn (1: Yes, 0: No)')
plt.ylabel('Frequency')
plt.show()

# 3. Explore the distribution of 'Tenure'
sns.histplot(df['tenure'], kde=True, color='orange')
plt.title('Distribution of Tenure (Subscription Length)')
plt.xlabel('Tenure (Months)')
plt.ylabel('Frequency')
plt.show()

# 4. Explore the relationship between 'Monthly Charges' and 'Total Charges'
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='MonthlyCharges', y='TotalCharges', hue='Churn', palette='coolwarm')
plt.title('Relationship Between Monthly Charges and Total Charges')
plt.xlabel('Monthly Charges')
plt.ylabel('Total Charges')
plt.show()

# 5. Hypothesis Testing Example: Correlation between 'Tenure' and 'Churn'
# Pearson correlation
correlation = df['tenure'].corr(df['Churn'])
print(f'Correlation between Tenure and Churn: {correlation:.2f}')

# 6. Create a new feature for Customer Loyalty (MonthlyCharges/TotalCharges ratio)
df['loyalty_ratio'] = df['MonthlyCharges'] / df['TotalCharges']

# 7. Exploring the new feature: Loyalty ratio vs Churn
sns.boxplot(data=df, x='Churn', y='loyalty_ratio')
plt.title('Loyalty Ratio by Churn Status')
plt.xlabel('Churn')
plt.ylabel('Loyalty Ratio (Monthly Charges / Total Charges)')
plt.show()

# 8. Model Building Example (Logistic Regression or Random Forest)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Prepare the data for modeling (simplified for this example)
X = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'loyalty_ratio']]
X = pd.get_dummies(X, drop_first=True)  # Encoding categorical variables
y = df['Churn']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions and evaluate the model
y_pred = model.predict(X_test)
print(f'Accuracy: {accuracy_score(y_test, y_pred):.2f}')
print('Confusion Matrix:\n', confusion_matrix(y_test, y_pred))
