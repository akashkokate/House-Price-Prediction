# House Price Prediction Project

A comprehensive machine learning project for predicting house prices using Linear Regression with advanced feature engineering, data cleaning, and visualization capabilities.

## 🏠 Project Overview

This project demonstrates a complete data science pipeline for house price prediction, including:

- **Data Acquisition**: Automatic download of Kaggle-style house price datasets
- **Data Cleaning**: Comprehensive preprocessing and feature engineering
- **Model Training**: Multiple Linear Regression variants with hyperparameter tuning
- **Visualization**: Rich visualizations using Matplotlib, Seaborn, and Plotly
- **Model Evaluation**: Comprehensive performance metrics and analysis

## 📊 Features

### Data Processing
- ✅ Automatic data download and preparation
- ✅ Missing value handling with intelligent imputation
- ✅ Outlier detection and treatment using IQR method
- ✅ Feature engineering with polynomial features
- ✅ Categorical variable encoding
- ✅ Feature scaling and normalization

### Machine Learning Models
- ✅ **Linear Regression**: Standard linear regression
- ✅ **Ridge Regression**: L2 regularization
- ✅ **Lasso Regression**: L1 regularization with feature selection
- ✅ **Elastic Net**: Combined L1 and L2 regularization
- ✅ Cross-validation and hyperparameter tuning
- ✅ Feature importance analysis

### Visualization
- ✅ Price distribution analysis
- ✅ Correlation matrix heatmaps
- ✅ Feature vs. price relationships
- ✅ Price trends and patterns
- ✅ Interactive 3D plots
- ✅ Model performance diagnostics
- ✅ Feature importance plots
- ✅ Comprehensive dashboard

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd house-price-prediction

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Complete Pipeline

```bash
python main.py
```

This will run the entire pipeline:
1. Download/create dataset
2. Clean and preprocess data
3. Train multiple models
4. Generate visualizations
5. Create analysis report

### 3. Individual Components

You can also run individual components:

```bash
# Download data only
python data_download.py

# Clean data only
python data_cleaning.py

# Train models only
python linear_regression_model.py

# Generate visualizations only
python visualization.py
```

## 📁 Project Structure

```
house-price-prediction/
├── main.py                     # Main pipeline orchestrator
├── data_download.py           # Data acquisition module
├── data_cleaning.py           # Data preprocessing module
├── linear_regression_model.py # ML model training
├── visualization.py           # Visualization module
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── data/                      # Data storage
│   ├── house_prices.csv
│   ├── house_prices_cleaned.csv
│   └── house_prices_cleaned_scaled.csv
├── models/                    # Trained models
│   └── house_price_model.pkl
├── plots/                     # Generated visualizations
│   ├── price_distribution.png
│   ├── correlation_matrix.png
│   ├── feature_vs_price.png
│   ├── price_trends.png
│   ├── model_performance.png
│   ├── feature_importance.png
│   ├── interactive_3d_plot.html
│   └── dashboard.html
└── reports/                   # Analysis reports
    └── analysis_report.md
```

## 🔧 Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms
- **matplotlib**: Static plotting
- **seaborn**: Statistical data visualization
- **plotly**: Interactive plotting
- **joblib**: Model persistence
- **requests**: HTTP library for data download

## 📈 Model Performance

The project trains multiple Linear Regression variants and automatically selects the best performing model based on:

- **R² Score**: Coefficient of determination
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **Cross-validation**: 5-fold CV score

## 🎯 Key Features

### Feature Engineering
- Price per square foot
- Bedroom to bathroom ratio
- Polynomial features (squared terms)
- Age and size categories
- Interaction features

### Data Quality
- Missing value imputation
- Outlier detection and capping
- Feature scaling
- Correlation analysis

### Model Selection
- Multiple algorithm comparison
- Hyperparameter optimization
- Cross-validation
- Feature importance ranking

## 📊 Sample Output

### Model Performance Example
```
Linear Regression:
  Test R²: 0.8542
  Test RMSE: 45,230.45
  CV R²: 0.8511 (±0.0234)

Ridge Regression:
  Test R²: 0.8567
  Test RMSE: 44,890.12
  CV R²: 0.8534 (±0.0212)
```

### Feature Importance Example
```
1. square_feet: 0.4523
2. bedrooms: 0.2341
3. bathrooms: 0.1876
4. age: -0.1234
5. distance_to_city: -0.0987
```

## 🎨 Visualizations

The project generates comprehensive visualizations:

1. **Price Distribution**: Histogram and box plots
2. **Correlation Matrix**: Feature relationships
3. **Feature vs Price**: Scatter plots with trend lines
4. **Price Trends**: Average prices by categories
5. **3D Interactive Plot**: Multi-dimensional analysis
6. **Model Performance**: Actual vs predicted plots
7. **Feature Importance**: Bar charts of feature significance
8. **Interactive Dashboard**: Comprehensive overview

## 📝 Usage Examples

### Making Predictions

```python
from linear_regression_model import HousePricePredictor

# Load trained model
predictor = HousePricePredictor()
predictor.load_model('models/house_price_model.pkl')

# Create sample data
sample_data = pd.DataFrame({
    'square_feet': [2000],
    'bedrooms': [3],
    'bathrooms': [2],
    'age': [10],
    'distance_to_city': [15]
})

# Make prediction
prediction = predictor.make_predictions(sample_data)
print(f"Predicted price: ${prediction[0]:,.2f}")
```

### Custom Analysis

```python
from data_cleaning import DataCleaner
from visualization import HousePriceVisualizer

# Load and clean data
cleaner = DataCleaner()
df = cleaner.load_data('data/house_prices.csv')
df_cleaned = cleaner.clean_dataset(df)

# Create visualizations
visualizer = HousePriceVisualizer()
visualizer.plot_price_distribution(df_cleaned)
visualizer.plot_correlation_matrix(df_cleaned)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Kaggle for providing house price datasets
- Scikit-learn for machine learning algorithms
- Matplotlib and Seaborn for visualization tools
- The data science community for best practices

## 📞 Contact

For questions or support, please open an issue on GitHub.

---

**Note**: This project is designed for educational and demonstration purposes. For production use, additional validation, error handling, and security measures should be implemented.

