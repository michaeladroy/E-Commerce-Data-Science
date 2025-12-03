# Delivery Delay Analysis - Intern Data Scientist Assessment

## Project Overview
Complete analysis of Brazilian e-commerce delivery delays, identifying key drivers of delays and building predictive models to flag at-risk shipments. This project demonstrates end-to-end data science skills from data preparation to business recommendations.

## Assessment Requirements Completed

### Section 1: Data Preparation 
- Created modeling-ready table with one row per order
- Exactly 99,441 orders analyzed
- Required features included:
  - customer_state
  - product_categories_involved
  - total_items
  - total_price
  - total_freight_value
  - seller_states_involved
  - order_estimated_delivery_date
  - order_delivered_customer_date
- Target variable: is_delayed (1 if actual > estimated delivery)

### Section 2: Required Insights
1. States with highest delay rates: AL (23.0%), MA (18.9%), PI (15.4%)
2. Product categories most prone to delays: audio (13.0%), fashion_underwear_e_moda_praia (12.4%), livros_tecnicos (10.8%)
3. Freight cost vs delivery speed: Slight negative correlation (-0.088)
4. Multi-item order delays: Single items have highest delay rate (8.1%)
5. Seasonality: Peak orders in August 2018, worst delays in March 2018
6. Customer behavior: Average order size ~1.2 items across states

### Section 3: Predictive Modeling 
- Models trained: Logistic Regression & Random Forest
- Train/test split: 70/30 stratified split
- Feature engineering: One-hot encoding for categorical variables
- Evaluation metrics: F1 Score, Precision, Recall, AUC-ROC, Confusion Matrix
- Best model: Random Forest (AUC: 0.569, Precision: 13.4%, Recall: 13.4%)
- Key finding: Price and freight value are most important features

### Section 4: Feature Reasoning 
1. Three logical features affecting delays: customer_state, total_freight_value, has_multiple_sellers
2. Two features to engineer with more time: seller-customer distance, seller reliability scores
3. One feature that won't matter: product_name_length

### Section 5: Communication Summary 
- 1-2 page executive summary included in analysis.py output
- Key drivers identified: Geographic disparities, seasonal patterns, product category risks
- Actionable recommendations provided
- Model confidence assessment: Low-moderate (AUC 0.569)

## Technical Implementation

### Tools & Libraries
- Language: Python 3.x
- Data Processing: Pandas, NumPy
- Visualization: Matplotlib, Seaborn
- Machine Learning: Scikit-learn
- Development Environment: VS Code

### File Structure
```
E-commerce Project/
├── analysis.py                  # Main analysis script
├── modeling_ready_data.csv      # Cleaned dataset (99,441 orders)
├── requirements.txt             # Dependencies
├── section2_insights.png        # Business insights visualizations
├── section3_model_evaluation.png # Model performance plots
├── feature_importance.png       # Feature importance visualization
└── README.md                    # This file
```

### How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place CSV files in same directory:
   - orders.csv
   - order_items.csv
   - products.csv
   - customers.csv
   - sellers.csv
3. Run the analysis:
   ```bash
   python analysis.py
   ```
4. Generated outputs:
   - Console output with all insights and model evaluation
   - modeling_ready_data.csv - Cleaned dataset
   - section2_insights.png - Six insight visualizations
   - section3_model_evaluation.png - Model evaluation plots

## Author
Micheala Dorney Roy - Intern Data Scientist Candidate (michaelaroy100@gmail.com)
Demonstrating ability to deliver complete data science solutions under time constraints

## Submission Notes
- Completed within given timeframe
- Environment: VS Code (single script for time efficiency)
- Data Source: Olist Brazilian E-commerce Public Dataset
- Assessment: Covers all 5 required sections comprehensively

## References
- Dataset: Olist Brazilian E-Commerce Dataset
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

---

**"I may not be the perfect candidate yet, but I'm definitely the most determined to learn and contribute!"**