import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import seaborn as sns

class DataCleaner:
    """
    Comprehensive data cleaning and preprocessing for house price prediction
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.imputer = SimpleImputer(strategy='median')
        
    def load_data(self, file_path):
        """Load the dataset"""
        try:
            df = pd.read_csv(file_path)
            print(f"Dataset loaded successfully: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def explore_data(self, df):
        """Basic data exploration"""
        print("=" * 50)
        print("DATA EXPLORATION")
        print("=" * 50)
        
        print(f"\nDataset Shape: {df.shape}")
        print(f"\nColumns: {list(df.columns)}")
        
        print("\nData Types:")
        print(df.dtypes)
        
        print("\nMissing Values:")
        missing_data = df.isnull().sum()
        print(missing_data[missing_data > 0])
        
        print("\nNumerical Columns Summary:")
        print(df.describe())
        
        print("\nFirst 5 rows:")
        print(df.head())
        
        return df
    
    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        print("\n" + "=" * 50)
        print("HANDLING MISSING VALUES")
        print("=" * 50)
        
        # Check for missing values
        missing_before = df.isnull().sum()
        print(f"Missing values before cleaning:\n{missing_before[missing_before > 0]}")
        
        # For numerical columns, fill with median
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df[col].isnull().sum() > 0:
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
                print(f"Filled missing values in {col} with median: {median_val:.2f}")
        
        # For categorical columns, fill with mode
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df[col].isnull().sum() > 0:
                mode_val = df[col].mode()[0]
                df[col].fillna(mode_val, inplace=True)
                print(f"Filled missing values in {col} with mode: {mode_val}")
        
        missing_after = df.isnull().sum()
        print(f"\nMissing values after cleaning:\n{missing_after[missing_after > 0]}")
        
        return df
    
    def handle_outliers(self, df, columns=None, method='iqr'):
        """Handle outliers using IQR method"""
        print("\n" + "=" * 50)
        print("HANDLING OUTLIERS")
        print("=" * 50)
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns
        
        outliers_removed = 0
        
        for col in columns:
            if col in df.columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
                outliers_count = len(outliers)
                
                if outliers_count > 0:
                    print(f"Found {outliers_count} outliers in {col}")
                    print(f"Range: [{lower_bound:.2f}, {upper_bound:.2f}]")
                    
                    # Cap outliers instead of removing them
                    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                    outliers_removed += outliers_count
        
        print(f"\nTotal outliers handled: {outliers_removed}")
        return df
    
    def encode_categorical_variables(self, df):
        """Encode categorical variables"""
        print("\n" + "=" * 50)
        print("ENCODING CATEGORICAL VARIABLES")
        print("=" * 50)
        
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
                print(f"Encoded {col} with {len(le.classes_)} categories")
        
        return df
    
    def create_features(self, df):
        """Create new features through feature engineering"""
        print("\n" + "=" * 50)
        print("FEATURE ENGINEERING")
        print("=" * 50)
        
        # Create interaction features
        if 'square_feet' in df.columns and 'bedrooms' in df.columns:
            df['price_per_sqft'] = df['price'] / df['square_feet']
            print("Created: price_per_sqft")
        
        if 'bedrooms' in df.columns and 'bathrooms' in df.columns:
            df['bedroom_bathroom_ratio'] = df['bedrooms'] / df['bathrooms']
            print("Created: bedroom_bathroom_ratio")
        
        # Create polynomial features for important numerical columns
        if 'square_feet' in df.columns:
            df['square_feet_squared'] = df['square_feet'] ** 2
            print("Created: square_feet_squared")
        
        if 'age' in df.columns:
            df['age_squared'] = df['age'] ** 2
            print("Created: age_squared")
        
        # Create bins for continuous variables
        if 'square_feet' in df.columns:
            df['size_category'] = pd.cut(df['square_feet'], 
                                       bins=5, 
                                       labels=['Very Small', 'Small', 'Medium', 'Large', 'Very Large'])
            df['size_category'] = df['size_category'].cat.codes
            print("Created: size_category")
        
        if 'age' in df.columns:
            df['age_category'] = pd.cut(df['age'], 
                                      bins=5, 
                                      labels=['New', 'Recent', 'Middle-aged', 'Old', 'Very Old'])
            df['age_category'] = df['age_category'].cat.codes
            print("Created: age_category")
        
        return df
    
    def scale_features(self, df, target_col='price'):
        """Scale numerical features"""
        print("\n" + "=" * 50)
        print("SCALING FEATURES")
        print("=" * 50)
        
        # Separate features and target
        feature_cols = [col for col in df.columns if col != target_col]
        
        # Scale features
        df_scaled = df.copy()
        df_scaled[feature_cols] = self.scaler.fit_transform(df[feature_cols])
        
        print(f"Scaled {len(feature_cols)} features")
        return df_scaled
    
    def clean_dataset(self, df, target_col='price'):
        """Complete data cleaning pipeline"""
        print("Starting data cleaning pipeline...")
        
        # Step 1: Explore data
        df = self.explore_data(df)
        
        # Step 2: Handle missing values
        df = self.handle_missing_values(df)
        
        # Step 3: Handle outliers
        df = self.handle_outliers(df)
        
        # Step 4: Encode categorical variables
        df = self.encode_categorical_variables(df)
        
        # Step 5: Create new features
        df = self.create_features(df)
        
        # Step 6: Scale features
        df_scaled = self.scale_features(df, target_col)
        
        print("\n" + "=" * 50)
        print("DATA CLEANING COMPLETED")
        print("=" * 50)
        print(f"Final dataset shape: {df_scaled.shape}")
        
        return df_scaled, df  # Return both scaled and unscaled versions

def main():
    """Main function to run data cleaning"""
    cleaner = DataCleaner()
    
    # Load data
    df = cleaner.load_data('data/house_prices.csv')
    
    if df is not None:
        # Clean the dataset
        df_scaled, df_unscaled = cleaner.clean_dataset(df)
        
        # Save cleaned datasets
        df_scaled.to_csv('data/house_prices_cleaned_scaled.csv', index=False)
        df_unscaled.to_csv('data/house_prices_cleaned.csv', index=False)
        
        print("\nCleaned datasets saved:")
        print("- data/house_prices_cleaned_scaled.csv")
        print("- data/house_prices_cleaned.csv")

if __name__ == "__main__":
    main()

