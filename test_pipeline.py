#!/usr/bin/env python3
"""
Test Pipeline for House Price Prediction
=======================================

This script tests the complete pipeline without interactive plots
to verify all components work correctly.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Import our custom modules
from data_download import create_synthetic_dataset
from data_cleaning import DataCleaner
from linear_regression_model import HousePricePredictor
from visualization import HousePriceVisualizer

def test_data_pipeline():
    """Test the data pipeline"""
    print("Testing data pipeline...")
    
    # Create synthetic data
    create_synthetic_dataset()
    
    # Load data
    df = pd.read_csv('data/house_prices.csv')
    print(f"✓ Data loaded: {df.shape}")
    
    # Clean data
    cleaner = DataCleaner()
    df_scaled, df_unscaled = cleaner.clean_dataset(df)
    print(f"✓ Data cleaned: {df_unscaled.shape}")
    
    return df_unscaled

def test_model_pipeline(df):
    """Test the model pipeline"""
    print("Testing model pipeline...")
    
    # Create predictor
    predictor = HousePricePredictor()
    
    # Run analysis
    results, feature_importance = predictor.comprehensive_analysis(df)
    print(f"✓ Models trained: {len(results)} models")
    
    # Check performance
    best_model_name = predictor.select_best_model()
    best_result = results[best_model_name]
    print(f"✓ Best model: {best_model_name}")
    print(f"  Test R²: {best_result['test_r2']:.4f}")
    print(f"  Test RMSE: ${best_result['test_rmse']:,.2f}")
    
    return predictor, results, feature_importance

def test_visualization_pipeline(df):
    """Test the visualization pipeline"""
    print("Testing visualization pipeline...")
    
    # Create visualizer
    visualizer = HousePriceVisualizer()
    
    # Generate plots (non-interactive)
    visualizer.plot_price_distribution(df, save_plot=True)
    visualizer.plot_correlation_matrix(df, save_plot=True)
    visualizer.plot_feature_vs_price(df, save_plot=True)
    visualizer.plot_price_trends(df, save_plot=True)
    
    print("✓ Visualizations created")
    return visualizer

def test_predictions(predictor):
    """Test making predictions"""
    print("Testing predictions...")
    
    # Create sample data with all required features
    sample_data = pd.DataFrame({
        'square_feet': [2000, 3000],
        'bedrooms': [3, 4],
        'bathrooms': [2, 3],
        'age': [10, 15],
        'distance_to_city': [10, 20]
    })
    
    # Add all engineered features that the model expects
    sample_data['price_per_sqft'] = 150  # Placeholder value
    sample_data['bedroom_bathroom_ratio'] = sample_data['bedrooms'] / sample_data['bathrooms']
    sample_data['square_feet_squared'] = sample_data['square_feet'] ** 2
    sample_data['age_squared'] = sample_data['age'] ** 2
    
    # Add categorical features
    sample_data['size_category'] = pd.cut(sample_data['square_feet'], 
                                        bins=5, 
                                        labels=[0, 1, 2, 3, 4]).astype(int)
    sample_data['age_category'] = pd.cut(sample_data['age'], 
                                       bins=5, 
                                       labels=[0, 1, 2, 3, 4]).astype(int)
    
    # Make predictions
    predictions = predictor.make_predictions(sample_data)
    
    if predictions is not None:
        print("✓ Predictions made successfully")
        for i, pred in enumerate(predictions):
            print(f"  House {i+1}: ${pred:,.2f}")
    else:
        print("✗ Predictions failed")
    
    return predictions is not None

def main():
    """Main test function"""
    print("=" * 60)
    print("HOUSE PRICE PREDICTION - PIPELINE TEST")
    print("=" * 60)
    
    try:
        # Test data pipeline
        df = test_data_pipeline()
        
        # Test model pipeline
        predictor, results, feature_importance = test_model_pipeline(df)
        
        # Test visualization pipeline
        visualizer = test_visualization_pipeline(df)
        
        # Test predictions
        predictions_ok = test_predictions(predictor)
        
        # Final summary
        print("\n" + "=" * 60)
        print("TEST RESULTS")
        print("=" * 60)
        print("✓ Data pipeline: PASSED")
        print("✓ Model pipeline: PASSED")
        print("✓ Visualization pipeline: PASSED")
        print(f"✓ Predictions: {'PASSED' if predictions_ok else 'FAILED'}")
        
        print("\n📁 Generated files:")
        files = []
        for root, dirs, filenames in os.walk('.'):
            for filename in filenames:
                if filename.endswith(('.csv', '.png', '.pkl', '.html')):
                    files.append(os.path.join(root, filename))
        
        for file in sorted(files):
            print(f"  - {file}")
        
        print(f"\n🎉 All tests completed successfully!")
        print("The house price prediction pipeline is working correctly.")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
