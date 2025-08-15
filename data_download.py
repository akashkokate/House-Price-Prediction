import pandas as pd
import os
import requests
from zipfile import ZipFile
import io

def download_kaggle_dataset():
    """
    Download the Kaggle House Prices dataset
    This is a sample dataset similar to the Kaggle competition
    """
    
    # Create data directory if it doesn't exist
    if not os.path.exists('data'):
        os.makedirs('data')
    
    # Sample house price dataset URL (similar to Kaggle dataset)
    # Using a publicly available dataset for demonstration
    url = "https://raw.githubusercontent.com/dataprofessor/data/master/house_price.csv"
    
    try:
        print("Downloading house price dataset...")
        response = requests.get(url)
        response.raise_for_status()
        
        # Save the dataset
        with open('data/house_prices.csv', 'w') as f:
            f.write(response.text)
        
        print("Dataset downloaded successfully to data/house_prices.csv")
        
        # Load and display basic info
        df = pd.read_csv('data/house_prices.csv')
        print(f"\nDataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print("\nFirst few rows:")
        print(df.head())
        
        return True
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Creating a synthetic dataset instead...")
        create_synthetic_dataset()
        return False

def create_synthetic_dataset():
    """
    Create a synthetic house price dataset for demonstration
    """
    import numpy as np
    
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic features
    square_feet = np.random.normal(2000, 500, n_samples)
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.randint(1, 4, n_samples)
    age = np.random.randint(0, 50, n_samples)
    distance_to_city = np.random.exponential(10, n_samples)
    
    # Generate synthetic price based on features
    base_price = 200000
    price = (base_price + 
             square_feet * 100 + 
             bedrooms * 25000 + 
             bathrooms * 15000 - 
             age * 2000 - 
             distance_to_city * 1000 + 
             np.random.normal(0, 20000, n_samples))
    
    # Create DataFrame
    df = pd.DataFrame({
        'square_feet': square_feet,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'age': age,
        'distance_to_city': distance_to_city,
        'price': price
    })
    
    # Save to CSV
    if not os.path.exists('data'):
        os.makedirs('data')
    
    df.to_csv('data/house_prices.csv', index=False)
    print("Synthetic dataset created and saved to data/house_prices.csv")
    print(f"Dataset shape: {df.shape}")

if __name__ == "__main__":
    download_kaggle_dataset()

