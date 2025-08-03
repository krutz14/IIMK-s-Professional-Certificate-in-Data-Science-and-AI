import pandas as pd
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('adult.csv')

# Check for missing values
#print(df.head(20))
#print("# Check basic structure")
#df.info()

#print("# Summary statistics for numerical columns")
#df.describe()

#print("# Count missing values")
df.isnull().sum()

#print("# Check for missing values represented as '?'")
df.replace('?', pd.NA, inplace=True)
df.isna().sum()

# 🧼 Observations from EDA:
# The dataset contains categorical and numerical columns.

# Some columns like workclass, occupation, and native-country have missing values encoded as "?".

# Numerical columns like age, hours-per-week, and education-num are clean.

# c) Handling Missing Values
# We observed missing values in:

# workclass

# occupation

# native-country

# Approach:
# Since these columns are categorical, and the number of missing values is relatively low, we'll use mode imputation (most frequent value):

for column in ['workclass', 'occupation', 'native.country']:
    df[column].fillna(df[column].mode()[0], inplace=True)

le = LabelEncoder()
df['sex'] = le.fit_transform(df['sex'])
df['income'] = le.fit_transform(df['income'])  # 0: <=50K, 1: >50K
#print(df.head(20))
df = pd.get_dummies(df, columns=[
    'workclass', 'education', 'marital.status', 
    'occupation', 'relationship', 'race', 'native.country'
])

corr = df.corr()
sns.heatmap(corr[['income']].sort_values(by='income', ascending=False), annot=True, cmap='coolwarm')
plt.title("Correlation with Target (income)")
plt.show()
df['age_group'] = pd.cut(df['age'], bins=[0, 25, 45, 65, 100], labels=['Young', 'Mid-Age', 'Senior', 'Elderly'])
df = pd.get_dummies(df, columns=['age_group'])
df['work_hours_level'] = pd.cut(df['hours.per.week'], bins=[0, 25, 40, 60, 100], labels=['Part-time', 'Full-time', 'Overtime', 'Extreme'])
df = pd.get_dummies(df, columns=['work_hours_level'])
#print(df.head(20))
