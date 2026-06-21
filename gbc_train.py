import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier

# 1. Load the dataset
df = pd.read_csv('D:\\AL_ML\\ML_Final_Exam\\ai4i2020.csv')

# 2. Data Cleaning
columns_to_drop = ['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
df_cleaned = df.drop(columns=columns_to_drop)

# 3. Feature Engineering (Creating Temperature_Diff)
df_cleaned['Temperature_Diff'] = df_cleaned['Process temperature [K]'] - df_cleaned['Air temperature [K]']

# 4. Separate features (X) and target variable (y)
X = df_cleaned.drop('Machine failure', axis=1)
y = df_cleaned['Machine failure']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 5. Create Preprocessing Pipeline
numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X_train.select_dtypes(include=['object']).columns

cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')), 
    ('encoder', OneHotEncoder(handle_unknown='ignore'))   
])

num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),  
    ('scaler', StandardScaler())                    
])

preprocessor = ColumnTransformer([
    ('num', num_pipe, numeric_cols),
    ('cat', cat_pipe, categorical_cols)
])

# 6. Initialize the model with the best hyperparameters found in Task 7
best_gbc = GradientBoostingClassifier(
    n_estimators=100, 
    max_depth=7, 
    learning_rate=0.05, 
    min_samples_split=2,
    random_state=42
)

# Combine preprocessor and model into the final pipeline
final_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor), 
    ('model', best_gbc)              
])

# 7. Train the final model
final_pipeline.fit(X_train, y_train)

# 8. Save the trained model using Pickle
with open('gbc_model.pkl', 'wb') as file:
    pickle.dump(final_pipeline, file)

print("Model successfully trained and saved as 'gbc_model.pkl'!")