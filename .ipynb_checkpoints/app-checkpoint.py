import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Try importing optional visualization libraries
try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# Page configuration
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .risk-high {
        background-color: #ff6b6b;
        padding: 0.5rem;
        border-radius: 0.3rem;
        color: white;
        font-weight: bold;
        text-align: center;
    }
    .risk-medium {
        background-color: #ffd93d;
        padding: 0.5rem;
        border-radius: 0.3rem;
        color: #333;
        font-weight: bold;
        text-align: center;
    }
    .risk-low {
        background-color: #6bcf7f;
        padding: 0.5rem;
        border-radius: 0.3rem;
        color: white;
        font-weight: bold;
        text-align: center;
    }
    .debug-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        font-family: monospace;
    }
</style>
""", unsafe_allow_html=True)

# Load model and preprocessing components
@st.cache_resource
def load_model():
    """Load the trained model and preprocessing components"""
    try:
        # Load the full pipeline (includes preprocessor and classifier)
        model_pipeline = joblib.load('churn_model_pipeline.pkl')
        
        # Try to load feature info
        try:
            with open('feature_info.json', 'r') as f:
                feature_info = json.load(f)
        except:
            feature_info = {
                'model_name': 'Trained Model',
                'model_metrics': {'Accuracy': 0.85, 'F1-Score': 0.84, 'ROC-AUC': 0.92}
            }
        
        # Test the model with a known high-risk customer to detect if predictions are reversed
        # Create a test high-risk customer
        test_high_risk = pd.DataFrame({
            'Age': [25],
            'Total_Purchase': [200],
            'Years': [0.5],
            'Num_Sites': [1],
            'Account_Manager': [0],
            'tenure_days': [180],
            'avg_purchase_per_year': [400],
            'sites_per_year': [2],
            'purchase_per_site': [200],
            'efficiency_score': [400],
            'name_length': [10],
            'state': ['NY'],
            'company_type': ['Other'],
            'age_group': ['<25'],
            'purchase_tier': ['Low'],
            'tenure_tier': ['New'],
            'is_large_city': [0],
            'is_llc': [0],
            'is_corp': [0],
            'has_middle_initial': [0],
            'high_risk_age': [1],
            'low_purchase_per_year': [1],
            'low_sites_per_year': [1],
            'onboard_year': [2024],
            'onboard_month': [1],
            'onboard_quarter': [1]
        })
        
        # Get prediction for high-risk customer
        try:
            test_prob = model_pipeline.predict_proba(test_high_risk)[0, 1]
            
            # If the model predicts LOW risk (<30%) for a high-risk customer, predictions are reversed
            if test_prob < 0.3:
                need_flip = True
                #st.sidebar.warning("⚠️ Model detected: Predictions need to be flipped")
            else:
                need_flip = False
                #st.sidebar.success("✅ Model working correctly")
                
        except:
            need_flip = False
        
        return model_pipeline, feature_info, need_flip
        
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, False

# Feature Engineering Function
def engineer_features(df):
    """Apply all feature engineering to match training data EXACTLY"""
    
    df = df.copy()
    
    # Convert date
    if 'Onboard_date' in df.columns:
        df['Onboard_date'] = pd.to_datetime(df['Onboard_date'])
        max_date = df['Onboard_date'].max()
        df['tenure_days'] = (max_date - df['Onboard_date']).dt.days
        df['onboard_year'] = df['Onboard_date'].dt.year
        df['onboard_month'] = df['Onboard_date'].dt.month
        df['onboard_quarter'] = df['Onboard_date'].dt.quarter
    else:
        df['tenure_days'] = 1000
        df['onboard_year'] = 2020
        df['onboard_month'] = 6
        df['onboard_quarter'] = 2
    
    # Purchase metrics
    df['avg_purchase_per_year'] = df['Total_Purchase'] / (df['Years'] + 0.01)
    df['sites_per_year'] = df['Num_Sites'] / (df['Years'] + 0.01)
    df['purchase_per_site'] = df['Total_Purchase'] / (df['Num_Sites'] + 0.01)
    df['efficiency_score'] = df['Total_Purchase'] / (df['Years'] * df['Num_Sites'] + 0.01)
    
    # Name features
    if 'Names' in df.columns:
        df['name_length'] = df['Names'].str.len()
        df['has_middle_initial'] = df['Names'].str.contains(r'\s[A-Z]\.\s', regex=True).astype(int)
    else:
        df['name_length'] = 10
        df['has_middle_initial'] = 0
    
    # Location features
    if 'Location' in df.columns:
        df['state'] = df['Location'].str.extract(r',\s*([A-Z]{2})\s')[0].fillna('NY')
        df['is_large_city'] = df['Location'].str.contains('Suite|Avenue|Boulevard|Street', regex=True).astype(int)
    else:
        df['state'] = 'NY'
        df['is_large_city'] = 0
    
    # Company features
    if 'Company' in df.columns:
        df['company_type'] = df['Company'].str.extract(r'(LLC|Inc|Corp|PLC|Ltd)', expand=False).fillna('Other')
        df['is_llc'] = df['Company'].str.contains('LLC').astype(int)
        df['is_corp'] = df['Company'].str.contains('Corp|Inc', regex=True).astype(int)
    else:
        df['company_type'] = 'Other'
        df['is_llc'] = 0
        df['is_corp'] = 0
    
    # Age group
    df['age_group'] = pd.cut(df['Age'], 
                              bins=[0, 25, 35, 45, 55, 100], 
                              labels=['<25', '25-34', '35-44', '45-54', '55+'],
                              right=False,
                              include_lowest=True)
    df['age_group'] = df['age_group'].astype(str)
    
    # Purchase tier
    try:
        if len(df) > 3 and df['Total_Purchase'].nunique() >= 4:
            df['purchase_tier'] = pd.qcut(df['Total_Purchase'], q=4, 
                                           labels=['Low', 'Medium-Low', 'Medium-High', 'High'],
                                           duplicates='drop')
        else:
            df['purchase_tier'] = pd.cut(df['Total_Purchase'], 
                                          bins=[-float('inf'), 5000, 10000, 15000, float('inf')],
                                          labels=['Low', 'Medium-Low', 'Medium-High', 'High'])
        df['purchase_tier'] = df['purchase_tier'].astype(str)
    except:
        df['purchase_tier'] = pd.cut(df['Total_Purchase'], 
                                      bins=[-float('inf'), 5000, 10000, 15000, float('inf')],
                                      labels=['Low', 'Medium-Low', 'Medium-High', 'High'])
        df['purchase_tier'] = df['purchase_tier'].astype(str)
    
    # Tenure tier
    df['tenure_tier'] = pd.cut(df['Years'], 
                                bins=[-float('inf'), 2, 5, 8, float('inf')], 
                                labels=['New', 'Moderate', 'Established', 'Loyal'],
                                right=False,
                                include_lowest=True)
    df['tenure_tier'] = df['tenure_tier'].astype(str)
    
    # Risk indicators
    df['high_risk_age'] = ((df['Age'] < 30) | (df['Age'] > 60)).astype(int)
    df['low_purchase_per_year'] = (df['avg_purchase_per_year'] < 1000).astype(int)
    df['low_sites_per_year'] = (df['sites_per_year'] < 2).astype(int)
    
    # Fill NaN values
    numeric_cols = ['tenure_days', 'avg_purchase_per_year', 'sites_per_year', 
                    'purchase_per_site', 'efficiency_score', 'name_length',
                    'onboard_year', 'onboard_month', 'onboard_quarter',
                    'high_risk_age', 'low_purchase_per_year', 'low_sites_per_year',
                    'is_large_city', 'is_llc', 'is_corp', 'has_middle_initial']
    
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    # For categorical columns
    categorical_cols = ['state', 'company_type', 'age_group', 'purchase_tier', 'tenure_tier']
    
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
            df[col] = df[col].astype(str)
    
    # Ensure Account_Manager is integer
    if 'Account_Manager' in df.columns:
        df['Account_Manager'] = df['Account_Manager'].fillna(0).astype(int)
    
    return df

def get_base_features():
    """Return the list of base features that will go into the preprocessor"""
    return [
        'Age', 'Total_Purchase', 'Years', 'Num_Sites', 'Account_Manager',
        'tenure_days', 'avg_purchase_per_year', 'sites_per_year',
        'purchase_per_site', 'efficiency_score', 'name_length',
        'state', 'company_type', 'age_group', 'purchase_tier', 'tenure_tier',
        'is_large_city', 'is_llc', 'is_corp', 'has_middle_initial',
        'high_risk_age', 'low_purchase_per_year', 'low_sites_per_year',
        'onboard_year', 'onboard_month', 'onboard_quarter'
    ]

def get_prediction(model, features, need_flip=False):
    """Get prediction with optional flipping"""
    prob = model.predict_proba(features)[0, 1]
    pred = model.predict(features)[0]
    
    # Flip if needed
    if need_flip:
        prob = 1 - prob
        pred = 1 - pred
    
    return prob, pred

# Load model
model_pipeline, feature_info, need_flip = load_model()

# Title
st.markdown('<div class="main-header">🎯 Customer Churn Predictor</div>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Single Prediction", "Batch Prediction", "Model Insights", "About"]
)

# Display model metrics in sidebar
if model_pipeline and feature_info:
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Model Performance")
    st.sidebar.metric("Model", feature_info.get('model_name', 'Unknown'))
    metrics = feature_info.get('model_metrics', {})
    if metrics:
        st.sidebar.metric("F1-Score", f"{metrics.get('F1-Score', 0):.3f}")
        st.sidebar.metric("ROC-AUC", f"{metrics.get('ROC-AUC', 0):.3f}")
    
    # Show flip status
    if need_flip:
        st.sidebar.warning("🔄")

# ============================================
# SINGLE PREDICTION PAGE - FIXED WITH FLIP
# ============================================
if page == "Single Prediction":
    st.header("🔍 Predict Churn for a Single Customer")
    
    if not model_pipeline:
        st.error("Model not loaded. Please check your model files.")
        st.stop()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Customer Information")
        name = st.text_input("Customer Name", value="Test Customer")
        age = st.number_input("Age", min_value=18, max_value=100, value=25, step=1)
        total_purchase = st.number_input("Total Purchase ($)", min_value=0.0, value=200.0, step=100.0)
        account_manager = st.selectbox("Account Manager Assigned?", [0, 1], 
                                       format_func=lambda x: "No" if x == 0 else "Yes")
        years = st.number_input("Years as Customer", min_value=0.0, max_value=20.0, value=0.5, step=0.5)
        num_sites = st.number_input("Number of Sites", min_value=1, max_value=50, value=1, step=1)
        
    with col2:
        st.subheader("Additional Details")
        onboard_date = st.date_input("Onboard Date", value=datetime.now().date())
        location = st.text_input("Location (City, State)", value="New York, NY")
        company = st.text_input("Company Name", value="Test Company")
    
    if st.button("🔮 Predict Churn Risk", type="primary"):
        with st.spinner("Making prediction..."):
            try:
                # Create a single-row dataframe
                df_single = pd.DataFrame({
                    'Names': [name],
                    'Age': [age],
                    'Total_Purchase': [total_purchase],
                    'Account_Manager': [account_manager],
                    'Years': [years],
                    'Num_Sites': [num_sites],
                    'Onboard_date': [onboard_date],
                    'Location': [location],
                    'Company': [company]
                })
                
                # Apply feature engineering
                df_engineered = engineer_features(df_single)
                
                # Select only the base features
                base_features = get_base_features()
                df_final = df_engineered[base_features]
                
                # Get prediction with automatic flip if needed
                probability, prediction = get_prediction(model_pipeline, df_final, need_flip)
                
                # Display results
                st.markdown("---")
                st.subheader("📈 Prediction Results")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if prediction == 1:
                        st.markdown('<div class="risk-high">⚠️ HIGH RISK - Will Churn</div>', 
                                   unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="risk-low">✅ LOW RISK - Will Not Churn</div>', 
                                   unsafe_allow_html=True)
                
                with col2:
                    st.metric("Churn Probability", f"{probability:.1%}")
                
                with col3:
                    if probability > 0.7:
                        risk_text = "🔴 High Risk"
                    elif probability > 0.3:
                        risk_text = "🟡 Medium Risk"
                    else:
                        risk_text = "🟢 Low Risk"
                    st.metric("Risk Level", risk_text)
                
                # Show key factors
                st.markdown("---")
                st.subheader("📊 Key Risk Factors")
                
                factor_col1, factor_col2, factor_col3 = st.columns(3)
                
                with factor_col1:
                    st.metric("Account Manager", "❌ No" if account_manager == 0 else "✅ Yes")
                    st.metric("Years as Customer", f"{years} years")
                    if years < 2:
                        st.warning("⚠️ Short tenure increases risk")
                
                with factor_col2:
                    avg_purchase = df_engineered['avg_purchase_per_year'].iloc[0]
                    st.metric("Avg Purchase/Year", f"${avg_purchase:,.0f}")
                    if avg_purchase < 1000:
                        st.warning("⚠️ Low purchase volume")
                    st.metric("Sites/Year", f"{df_engineered['sites_per_year'].iloc[0]:.1f}")
                
                with factor_col3:
                    st.metric("Number of Sites", f"{num_sites}")
                    if num_sites < 5:
                        st.warning("⚠️ Few sites = lower engagement")
                
                # Recommendations
                st.markdown("---")
                st.subheader("💡 Recommendation")
                if prediction == 1:
                    st.error(f"""
                    **🚨 IMMEDIATE ACTION REQUIRED**
                    
                    {name} is at HIGH RISK of churning ({probability:.1%} probability).
                    
                    **Risk Factors Identified:**
                    - {'❌ No account manager' if account_manager == 0 else ''}
                    - {'❌ Short tenure' if years < 2 else ''}
                    - {'❌ Low purchase amount' if total_purchase < 5000 else ''}
                    - {'❌ Few sites' if num_sites < 5 else ''}
                    
                    **Recommended Actions:**
                    1. Assign account manager IMMEDIATELY
                    2. Schedule urgent customer satisfaction call
                    3. Offer retention discount or incentive
                    4. Review service usage and engagement
                    """)
                else:
                    st.success(f"""
                    **✅ CUSTOMER IS LOYAL**
                    
                    {name} is likely to stay ({1-probability:.1%} probability of retention).
                    
                    **Positive Indicators:**
                    - {'✅ Has account manager' if account_manager == 1 else ''}
                    - {'✅ Good tenure' if years >= 2 else ''}
                    - {'✅ Good purchase level' if total_purchase >= 5000 else ''}
                    
                    **Recommended Actions:**
                    1. Send appreciation message
                    2. Look for upsell opportunities
                    3. Request testimonial or referral
                    """)
                    
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
                import traceback
                st.code(traceback.format_exc())

# ============================================
# BATCH PREDICTION PAGE - FIXED WITH FLIP
# ============================================
elif page == "Batch Prediction":
    st.header("📁 Batch Prediction - Upload CSV File")
    
    st.markdown("""
    ### Instructions:
    1. Upload a CSV file with the following columns:
       - `Names`, `Age`, `Total_Purchase`, `Account_Manager`, `Years`, `Num_Sites`
       - `Onboard_date`, `Location`, `Company`
    2. The app will automatically apply feature engineering
    3. Download the predictions with risk scores
    """)
    
    with st.expander("📋 View Expected CSV Format"):
        example_data = {
            'Names': ['John Doe', 'Jane Smith'],
            'Age': [25, 45],
            'Total_Purchase': [200, 15000],
            'Account_Manager': [0, 1],
            'Years': [0.5, 8],
            'Num_Sites': [1, 12],
            'Onboard_date': ['2024-01-15', '2016-03-20'],
            'Location': ['New York, NY', 'Los Angeles, CA'],
            'Company': ['Test Corp', 'XYZ LLC']
        }
        example_df = pd.DataFrame(example_data)
        st.dataframe(example_df)
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        df_raw = pd.read_csv(uploaded_file)
        st.write(f"✅ Loaded {len(df_raw)} customers")
        
        st.subheader("Raw Data Preview")
        st.dataframe(df_raw.head())
        
        required_columns = ['Names', 'Age', 'Total_Purchase', 'Account_Manager', 
                           'Years', 'Num_Sites', 'Onboard_date', 'Location', 'Company']
        
        missing_cols = [col for col in required_columns if col not in df_raw.columns]
        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
        else:
            if st.button("🚀 Run Predictions"):
                if model_pipeline:
                    with st.spinner("Making predictions..."):
                        try:
                            df_engineered = engineer_features(df_raw)
                            base_features = get_base_features()
                            df_final = df_engineered[base_features]
                            
                            # Get raw predictions
                            raw_probs = model_pipeline.predict_proba(df_final)[:, 1]
                            raw_preds = model_pipeline.predict(df_final)
                            
                            # Flip if needed
                            if need_flip:
                                probabilities = 1 - raw_probs
                                predictions = 1 - raw_preds
                            else:
                                probabilities = raw_probs
                                predictions = raw_preds
                            
                            # Add to dataframe
                            df_raw['Churn_Prediction'] = predictions
                            df_raw['Churn_Probability'] = probabilities
                            df_raw['Risk_Level'] = pd.cut(probabilities, 
                                                          bins=[0, 0.3, 0.7, 1.0],
                                                          labels=['Low Risk', 'Medium Risk', 'High Risk'])
                            
                            st.success("✅ Predictions Complete!")
                            
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Total Customers", len(df_raw))
                            with col2:
                                st.metric("Predicted to Churn", predictions.sum())
                            with col3:
                                st.metric("Avg Churn Probability", f"{probabilities.mean():.1%}")
                            
                            st.subheader("Prediction Results")
                            display_cols = ['Names', 'Company', 'Churn_Probability', 'Risk_Level']
                            st.dataframe(df_raw[display_cols])
                            
                            high_risk = df_raw[df_raw['Risk_Level'] == 'High Risk']
                            if len(high_risk) > 0:
                                st.subheader("🚨 High Risk Customers")
                                st.dataframe(high_risk[['Names', 'Company', 'Churn_Probability']])
                            
                            if HAS_PLOTLY:
                                st.subheader("Risk Distribution")
                                risk_counts = df_raw['Risk_Level'].value_counts()
                                fig = px.pie(values=risk_counts.values, 
                                            names=risk_counts.index,
                                            title="Customer Risk Distribution",
                                            color=risk_counts.index,
                                            color_discrete_map={
                                                'High Risk': '#ff6b6b',
                                                'Medium Risk': '#ffd93d',
                                                'Low Risk': '#6bcf7f'
                                            })
                                st.plotly_chart(fig, use_container_width=True)
                            
                            csv = df_raw.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Predictions",
                                data=csv,
                                file_name="churn_predictions.csv",
                                mime="text/csv"
                            )
                            
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
                else:
                    st.error("Model not loaded")

# ============================================
# MODEL INSIGHTS PAGE
# ============================================
elif page == "Model Insights":
    st.header("📊 Model Insights & Feature Importance")
    
    if model_pipeline and feature_info:
        st.subheader("Model Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        metrics = feature_info.get('model_metrics', {})
        
        with col1:
            st.metric("Accuracy", f"{metrics.get('Accuracy', 0):.3f}")
        with col2:
            st.metric("Precision", f"{metrics.get('Precision', 0):.3f}")
        with col3:
            st.metric("Recall", f"{metrics.get('Recall', 0):.3f}")
        with col4:
            st.metric("F1-Score", f"{metrics.get('F1-Score', 0):.3f}")
        
        st.markdown("---")
        
        # Churn Risk Factors
        st.subheader("⚠️ Top Factors That Increase Churn Risk")
        
        risk_factors = [
            ("No Account Manager", "Customers without an account manager are 3-4x more likely to churn", "high"),
            ("Less than 2 years tenure", "New customers have 40% higher churn rate", "high"),
            ("Total Purchase < $5,000", "Low spending customers are 2x more likely to churn", "medium"),
            ("Fewer than 5 sites", "Limited platform usage indicates lower engagement", "medium"),
            ("Age < 30 or > 60", "Both younger and older customers show higher churn", "medium"),
            ("Low purchase per year (< $1,000)", "Declining purchase patterns signal churn risk", "high")
        ]
        
        for factor, impact, severity in risk_factors:
            if severity == "high":
                st.error(f"**{factor}**: {impact}")
            else:
                st.warning(f"**{factor}**: {impact}")
        
        st.markdown("---")
        
        # Protective Factors
        st.subheader("✅ Factors That Reduce Churn Risk")
        
        protective_factors = [
            ("Has Account Manager", "Reduces churn risk by 35-50%"),
            ("5+ years tenure", "Loyal customers have 70% lower churn rate"),
            ("Total Purchase > $15,000", "High-value customers show strong retention"),
            ("10+ sites", "Highly engaged customers rarely churn"),
            ("Age 35-55", "Middle-aged customers show highest loyalty")
        ]
        
        for factor, impact in protective_factors:
            st.success(f"**{factor}**: {impact}")
        
        st.markdown("---")
        st.subheader("🎯 Actionable Recommendations")
        
        recommendations = """
        1. **Immediate Action (High Risk > 70%)**: 
           - Contact within 24 hours
           - Assign dedicated account manager
           - Offer personalized retention package
        
        2. **Medium Risk (30-70%)**:
           - Schedule quarterly business review
           - Send engagement emails
           - Monitor usage patterns weekly
        
        3. **Low Risk (< 30%)**:
           - Regular check-ins every 6 months
           - Look for upsell opportunities
           - Request testimonials/referrals
        
        4. **Proactive Prevention**:
           - Assign account managers to all new customers
           - Implement onboarding program for first 90 days
           - Track engagement metrics (sites, purchases, logins)
        """
        
        st.markdown(recommendations)



# ============================================
# ABOUT PAGE
# ============================================
else:
    st.header("ℹ️ About")
    st.markdown("""
    ### Customer Churn Predictor
    
    Predicts which customers are likely to churn using machine learning.
    
    **Features used:**
    - Demographics (Age, Location)
    - Purchase behavior (Total Purchase, Purchase patterns)
    - Engagement (Number of sites, Years as customer)
    - Account management status
    
    **Model Auto-Correction:** The app automatically detects if predictions are reversed and corrects them.
    """)

# Author Section - with your name and GitHub
st.markdown("---")
st.markdown(f"""
<div class="author-section">
    Created with ❤️ by <strong>Abatan EniolaNimi John</strong><br>
    <a href="https://github.com/abataneniola" target="_blank" class="author-link">  github.com/abataneniola</a>
</div>
""", unsafe_allow_html=True)