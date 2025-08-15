#!/usr/bin/env python3
"""
House Price Prediction - Complete Pipeline
==========================================

This script runs the complete house price prediction pipeline:
1. Data download and preparation
2. Data cleaning and feature engineering
3. Model training and evaluation
4. Visualization and analysis

Author: Data Scientist
Date: 2024
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# Import our custom modules
from data_download import download_kaggle_dataset
from data_cleaning import DataCleaner
from linear_regression_model import HousePricePredictor
from visualization import HousePriceVisualizer

def print_header(title):
    """Print a formatted header"""
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)

def print_step(step_num, step_name):
    """Print a formatted step"""
    print(f"\n[STEP {step_num}] {step_name}")
    print("-" * 40)

def check_dependencies():
    """Check if all required packages are installed"""
    print_header("DEPENDENCY CHECK")
    
    required_packages = [
        'pandas', 'numpy', 'scikit-learn', 'matplotlib', 
        'seaborn', 'plotly', 'joblib', 'requests'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nMissing packages: {missing_packages}")
        print("Please install missing packages using:")
        print("pip install -r requirements.txt")
        return False
    
    print("\nAll dependencies are satisfied!")
    return True

def create_directories():
    """Create necessary directories"""
    directories = ['data', 'models', 'plots', 'reports']
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Created directory: {directory}")

def run_data_pipeline():
    """Run the complete data pipeline"""
    print_header("DATA PIPELINE")
    
    # Step 1: Download data
    print_step(1, "Downloading Dataset")
    success = download_kaggle_dataset()
    
    if not success:
        print("Failed to download dataset. Creating synthetic data...")
        from data_download import create_synthetic_dataset
        create_synthetic_dataset()
    
    # Step 2: Data cleaning
    print_step(2, "Data Cleaning and Feature Engineering")
    cleaner = DataCleaner()
    df = cleaner.load_data('data/house_prices.csv')
    
    if df is not None:
        df_scaled, df_unscaled = cleaner.clean_dataset(df)
        
        # Save cleaned datasets
        df_scaled.to_csv('data/house_prices_cleaned_scaled.csv', index=False)
        df_unscaled.to_csv('data/house_prices_cleaned.csv', index=False)
        
        print("✓ Data cleaning completed")
        return df_unscaled
    else:
        print("✗ Data cleaning failed")
        return None

def run_model_pipeline(df):
    """Run the model training pipeline"""
    print_header("MODEL PIPELINE")
    
    # Step 3: Model training
    print_step(3, "Training Linear Regression Models")
    predictor = HousePricePredictor()
    
    # Run comprehensive analysis
    results, feature_importance = predictor.comprehensive_analysis(df)
    
    print("✓ Model training completed")
    return predictor, results, feature_importance

def run_visualization_pipeline(df, predictor, results):
    """Run the visualization pipeline"""
    print_header("VISUALIZATION PIPELINE")
    
    # Step 4: Data visualization
    print_step(4, "Creating Visualizations")
    visualizer = HousePriceVisualizer()
    
    # Generate all plots
    visualizer.generate_all_plots(df)
    
    # Create model performance plots
    if results:
        best_model_name = predictor.select_best_model()
        best_result = results[best_model_name]
        
        visualizer.plot_model_performance(
            best_result['y_test'], 
            best_result['y_pred_test']
        )
        
        if hasattr(predictor.best_model, 'coef_'):
            feature_importance = np.abs(predictor.best_model.coef_)
            visualizer.plot_feature_importance(
                feature_importance, 
                predictor.feature_names
            )
    
    print("✓ Visualizations completed")

def generate_report(df, results, feature_importance):
    """Generate a comprehensive report"""
    print_header("REPORT GENERATION")
    
    report_content = []
    report_content.append("# House Price Prediction Analysis Report")
    report_content.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_content.append("")
    
    # Dataset information
    report_content.append("## Dataset Information")
    report_content.append(f"- Total samples: {len(df)}")
    report_content.append(f"- Features: {len(df.columns) - 1}")
    report_content.append(f"- Target variable: price")
    report_content.append("")
    
    # Data summary
    report_content.append("## Data Summary")
    report_content.append("```")
    report_content.append(df.describe().to_string())
    report_content.append("```")
    report_content.append("")
    
    # Model performance
    if results:
        report_content.append("## Model Performance")
        for model_name, result in results.items():
            report_content.append(f"### {model_name}")
            report_content.append(f"- Test R²: {result['test_r2']:.4f}")
            report_content.append(f"- Test RMSE: {result['test_rmse']:.2f}")
            report_content.append(f"- Test MAE: {result['test_mae']:.2f}")
            report_content.append(f"- CV R²: {result['cv_mean']:.4f} (±{result['cv_std']*2:.4f})")
            report_content.append("")
    
    # Feature importance
    if feature_importance is not None:
        report_content.append("## Feature Importance")
        report_content.append("Top 10 most important features:")
        report_content.append("```")
        report_content.append(feature_importance.head(10).to_string(index=False))
        report_content.append("```")
        report_content.append("")
    
    # Save report
    report_path = 'reports/analysis_report.md'
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_content))
    
    print(f"✓ Report generated: {report_path}")

def main():
    """Main function to run the complete pipeline"""
    print_header("HOUSE PRICE PREDICTION PIPELINE")
    print("This script will run the complete house price prediction analysis.")
    print("The pipeline includes data preparation, cleaning, modeling, and visualization.")
    
    # Check dependencies
    if not check_dependencies():
        print("Please install missing dependencies and run again.")
        return
    
    # Create directories
    create_directories()
    
    try:
        # Run data pipeline
        df = run_data_pipeline()
        if df is None:
            print("Data pipeline failed. Exiting.")
            return
        
        # Run model pipeline
        predictor, results, feature_importance = run_model_pipeline(df)
        
        # Run visualization pipeline
        run_visualization_pipeline(df, predictor, results)
        
        # Generate report
        generate_report(df, results, feature_importance)
        
        # Final summary
        print_header("PIPELINE COMPLETED SUCCESSFULLY")
        print("✓ Data downloaded and cleaned")
        print("✓ Models trained and evaluated")
        print("✓ Visualizations created")
        print("✓ Report generated")
        print("\nOutput files:")
        print("- data/house_prices_cleaned.csv (cleaned dataset)")
        print("- models/house_price_model.pkl (trained model)")
        print("- plots/ (visualization files)")
        print("- reports/analysis_report.md (analysis report)")
        
        # Sample predictions
        print("\n" + "=" * 40)
        print("SAMPLE PREDICTIONS")
        print("=" * 40)
        predictor.generate_sample_predictions()
        
    except Exception as e:
        print(f"\nError during pipeline execution: {e}")
        print("Please check the error and try again.")
        return

if __name__ == "__main__":
    main()

