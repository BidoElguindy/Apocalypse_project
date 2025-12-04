
# Imports

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go 
import plotly.express as px
import plotly.figure_factory as ff
import joblib
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler 

##########################################################################################################################

st.set_page_config(
    layout="wide",
    page_title="🌍 Survivability Data Explorer", # Define your overall page title
    page_icon="🌍",                           # Define your overall page icon
    initial_sidebar_state="auto"             # Or "expanded" or "collapsed" - this applies on first load
)

##########################################################################################################################
# Load data and defining constants
##########################################################################################################################

results_df = pd.read_csv('survivability_results.csv')
df = pd.read_csv('df_states.csv')

features_dict = {
    'Pillar 1: Environmental Stability': { 
        'avg_temp_celsius': {'type': 'optimal_range', 'ideal_min': 18, 'ideal_max': 26}, 
        'elevation_m': {'type': 'optimal_range', 'ideal_min': 50, 'ideal_max': 1000},
        'rainy_days_percentage': {'type': 'optimal_range', 'ideal_min': 25, 'ideal_max': 50},
        'log_humidity_percentage': {'type': 'optimal_range', 'ideal_min': np.log1p(40), 'ideal_max':np.log1p(50)},
        
    },
    "Pillar 2: Hazard Exposure": {
        'min_dist_to_most_dangerous_volcano_km': {'higher_is_better': True}, 
        'log_min_dist_to_nuclear_plant_km': {'higher_is_better': True},
        'log_earthquake_events': {'higher_is_better': False},
        'log_tsunami_events': {'higher_is_better': False},
        'log_volcano_events': {'higher_is_better': False},
        'flood_severity_score': {'higher_is_better': False},
        'ecological_threat_index': {'higher_is_better': False},
    },
    'Pillar 3: Resource Availability & Infrastructure': {
        'arable_land_percentage': {'higher_is_better': True},
        'agricultural_land_percentage': {'higher_is_better': True}, 
        'clean_water_percentage': {'higher_is_better': True},
        'log_avg_precip_mm': {'higher_is_better': True},
        'log_electricity_access_percentage': {'higher_is_better': True},
        'Cause_of_death_communicable_percentage': {'higher_is_better': False}
    },
    "Pillar 4: Societal Stability & Health Systems": {
        'log_pop_density_km2': {'higher_is_better': False},
        'peace_index': {'higher_is_better': False},
        'physicians_per_1k': {'higher_is_better': True},
        'hosp_beds_per_1k': {'higher_is_better': True},
    }
}

DEEP_DIVE_FEATURE_INFO = {
    'Pillar 1: Environmental Stability': [

        {'raw_col': 'avg_temp_celsius', 'norm_col': 'avg_temp_celsius_norm', 'label': 'Avg. Temperature (°C)'},
        {'raw_col': 'elevation_m', 'norm_col': 'elevation_m_norm', 'label': 'Elevation (m)'},
        {'raw_col': 'rainy_days_percentage', 'norm_col': 'rainy_days_percentage_norm', 'label': 'Rainy Days (%)'},
        {'raw_col': 'log_humidity_percentage', 'norm_col': 'log_humidity_percentage_norm', 'label': 'Log Humidity (%)'},
    ],
    "Pillar 2: Hazard Exposure": [
        {'raw_col': 'min_dist_to_most_dangerous_volcano_km', 'norm_col': 'min_dist_to_most_dangerous_volcano_km_norm', 'label': 'Dist. to Dangerous Volcano (km)'},
        {'raw_col': 'log_min_dist_to_nuclear_plant_km', 'norm_col': 'log_min_dist_to_nuclear_plant_km_norm', 'label': 'Log Dist. to Nuclear Plant (km)'},
        {'raw_col': 'log_earthquake_events', 'norm_col': 'log_earthquake_events_norm', 'label': 'Log Earthquake Events'},
        {'raw_col': 'log_tsunami_events', 'norm_col': 'log_tsunami_events_norm', 'label': 'Log Tsunami Events'},
        {'raw_col': 'log_volcano_events', 'norm_col': 'log_volcano_events_norm', 'label': 'Log Volcano Events'},
        {'raw_col': 'flood_severity_score', 'norm_col': 'flood_severity_score_norm', 'label': 'Flood Severity Score'},
        {'raw_col': 'ecological_threat_index', 'norm_col': 'ecological_threat_index_norm', 'label': 'Ecological Threat Index'},
    ],
    'Pillar 3: Resource Availability & Infrastructure': [
        {'raw_col': 'arable_land_percentage', 'norm_col': 'arable_land_percentage_norm', 'label': 'Arable Land (%)'},
        {'raw_col': 'agricultural_land_percentage', 'norm_col': 'agricultural_land_percentage_norm', 'label': 'Agricultural Land (%)'},
        {'raw_col': 'clean_water_percentage', 'norm_col': 'clean_water_percentage_norm', 'label': 'Clean Water Access (%)'},
        {'raw_col': 'log_avg_precip_mm', 'norm_col': 'log_avg_precip_mm_norm', 'label': 'Log Avg. Precipitation (mm)'},
        {'raw_col': 'log_electricity_access_percentage', 'norm_col': 'log_electricity_access_percentage_norm', 'label': 'Log Electricity Access (%)'},
        {'raw_col': 'Cause_of_death_communicable_percentage', 'norm_col': 'Cause_of_death_communicable_percentage_norm', 'label': 'Deaths by Communicable Disease (%)'}
    ],
    "Pillar 4: Societal Stability & Health Systems": [
        {'raw_col': 'log_pop_density_km2', 'norm_col': 'log_pop_density_km2_norm', 'label': 'Log Population Density (per Km2)'},
        {'raw_col': 'peace_index', 'norm_col': 'peace_index_norm', 'label': 'Peace Index'}, # Note: _norm might be peace_index_norm
        {'raw_col': 'physicians_per_1k', 'norm_col': 'physicians_per_1k_norm', 'label': 'Physicians per 1k'},
        {'raw_col': 'hosp_beds_per_1k', 'norm_col': 'hosp_beds_per_1k_norm', 'label': 'Hospital Beds per 1k'},
    ]
}


##########################################################################################################################
# Pre-calculating global averages for all NORMALIZED features for comparison charts
##########################################################################################################################


global_avg_norm_scores_for_deep_dive = {}
if results_df is not None:
    for pillar_display_name_key, features_list in DEEP_DIVE_FEATURE_INFO.items():
        for feat_info in features_list:
            norm_col = feat_info['norm_col']
            if norm_col in results_df.columns:
                # Ensure column is numeric before calculating mean
                results_df[norm_col] = pd.to_numeric(results_df[norm_col], errors='coerce')
                global_avg_norm_scores_for_deep_dive[norm_col] = results_df[norm_col].mean()
            else:
                # This warning will appear if your results_df is missing expected _norm columns
                st.warning(f"Deep Dive Setup: Normalized column '{norm_col}' for feature '{feat_info['label']}' not found in results_df. Comparison graph for this feature may be incomplete or fail.")
                global_avg_norm_scores_for_deep_dive[norm_col] = np.nan 
else:
    st.error("results_df not loaded. Cannot calculate global averages for deep dive.")


##########################################################################################################################
# Loading prediction model and ireprocessing it ---
##########################################################################################################################

@st.cache_resource # Cache these to load only once
def load_prediction_assets():
    try:
        model = joblib.load('survivability_predictor_model.joblib')
        scaler = joblib.load('model_feature_scaler.joblib') # The scaler saved during model training
        feature_names_for_model = joblib.load('model_feature_names.joblib')
        return model,scaler, feature_names_for_model
    except FileNotFoundError as e:
        st.error(f"Error loading model assets: {e}. Please ensure all .joblib files are in the correct directory.")
        return None, None, None, None

predictor_model, model_scaler, model_feature_names = load_prediction_assets()


##########################################################################################################################

feature_stats = {}
if df is not None and model_feature_names is not None:
    for model_feature_name in model_feature_names:
        raw_feature_equivalent = model_feature_name
        if model_feature_name.startswith("log_"):
            # Attempt to find the non-log version in df
            # if model_feature_name is 'log_earthquake_events', look for 'earthquake_events' in df
            possible_raw_name = model_feature_name[4:] # Removes "log_"
            if possible_raw_name in df.columns:
                raw_feature_equivalent = possible_raw_name

        
        if raw_feature_equivalent in df.columns:
            series = pd.to_numeric(df[raw_feature_equivalent], errors='coerce').dropna()
            if not series.empty:
                min_val_stat = 0.0 if model_feature_name.startswith("log_") else series.min()
                feature_stats[model_feature_name] = { # Store stats against the model_feature_name for easy lookup
                    'min': min_val_stat, 
                    'max': series.max(), 
                    'mean': series.mean(),
                    'raw_equivalent_for_label': raw_feature_equivalent #
                }
            else: #
                feature_stats[model_feature_name] = {'min': 0.0, 'max': 100.0, 'mean': 10.0 if model_feature_name.startswith("log_") else 50.0, 'raw_equivalent_for_label': raw_feature_equivalent}
        else:

            st.warning(f"Could not find '{raw_feature_equivalent}' in df_states.csv for input suggestions for '{model_feature_name}'. Using generic defaults.")
            feature_stats[model_feature_name] = {'min': 0.0, 'max': 1000.0, 'mean': 50.0, 'raw_equivalent_for_label': model_feature_name}


if 'Final_Survivability_Score' in results_df.columns:
    results_df['Original_Rank'] = results_df['Final_Survivability_Score'].rank(method='min', ascending=False).astype(int)

##########################################################################################################################
# Intro
##########################################################################################################################

if "intro_complete" not in st.session_state:
    st.session_state.intro_complete = False
    
if "selected_survival_state" not in st.session_state:
    st.session_state.selected_survival_state = None
    
if "show_results" not in st.session_state:
    st.session_state.show_results = False

def select_state():
    st.session_state.selected_survival_state = st.session_state.survival_state_choice
    st.session_state.show_results = True
    
def continue_to_main_app():
    st.session_state.intro_complete = True

# Main conditional flow to show either intro or main app
if not st.session_state.intro_complete:
    
    if not st.session_state.show_results:
        st.markdown("""
        <style>
        .apocalypse-title {
            font-size: 48px;
            font-weight: bold;
            color: #ff4b4b;
            text-align: center;
            margin-bottom: 30px;
            text-shadow: 2px 2px 4px #000000;
        }
        .apocalypse-text {
            font-size: 24px;
            text-align: center;
            margin-bottom: 40px;
        }
        </style>
        <div class="full-bg"></div>
        <div class="center-content">
            <h1 class="apocalypse-title">THE END IS NEAR</h1>
            <p class="apocalypse-text">You've got 24 hours before the apocalypse hits. Every region offers a chance... but some better than others.</p>
            <p class="apocalypse-text">Pick a state to take shelter — your survival depends on it...</p>
        </div>
        """, unsafe_allow_html=True)
        
        all_states = sorted(results_df['state'].unique().tolist())
        
        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            st.selectbox(
                "Choose your survival location:",
                options=all_states,
                index=0,
                key="survival_state_choice"
            )
            
            st.button(
                "CONFIRM LOCATION", 
                type="primary",
                on_click=select_state,
                use_container_width=True
            )
    
    else:
        # Show results of their state choice
        chosen_state = st.session_state.selected_survival_state
        state_data = results_df[results_df['state'] == chosen_state]
        
        if not state_data.empty:
            survival_score = state_data['Final_Survivability_Score'].values[0]
            rank = results_df['Final_Survivability_Score'].rank(ascending=False)[state_data.index[0]]
            total_states = len(results_df)
            
            # Calculate a survival message based on their percentile
            percentile = (total_states - rank + 1) / total_states * 100
            
            if percentile >= 90:
                survival_message = "EXCELLENT CHOICE! You're among the elite survivors."
                survival_color = "#2ecc71"  # Green
            elif percentile >= 70:
                survival_message = "GOOD DECISION! Your chances are better than most."
                survival_color = "#27ae60"  # Darker green
            elif percentile >= 50:
                survival_message = "REASONABLE CHOICE. You might make it through this."
                survival_color = "#f1c40f"  # Yellow
            elif percentile >= 30:
                survival_message = "RISKY LOCATION. Prepare for significant challenges."
                survival_color = "#e67e22"  # Orange
            else:
                survival_message = "GRAVE MISTAKE. Your survival prospects are grim."
                survival_color = "#e74c3c"  # Red
            
            st.markdown(f"""
            <style>
            .result-container {{
                text-align: center;
                padding: 50px 20px;
                border-radius: 10px;
                margin: 50px auto;
                max-width: 800px;
            }}
            .result-title {{
                font-size: 36px;
                color: white;
                margin-bottom: 20px;
            }}
            .location-name {{
                font-size: 48px;
                font-weight: bold;
                color: #3498db;
                margin-bottom: 30px;
            }}
            .survival-score {{
                font-size: 28px;
                margin: 20px 0;
                color: white;
            }}
            .survival-message {{
                font-size: 32px;
                font-weight: bold;
                color: {survival_color};
                margin: 30px 0;
            }}
            .rank-info {{
                font-size: 22px;
                color: #bdc3c7;
                margin-bottom: 40px;
            }}

            </style>
            
            <div class="full-bg"></div>
            <div class="result-container">
                <h1 class="result-title">YOUR DESTINY AWAITS IN</h1>
                <h2 class="location-name">{chosen_state}</h2>
                <p class="survival-score">Survivability Score: {survival_score:.4f}</p>
                <p class="rank-info">Ranked #{int(rank)} out of {total_states} locations worldwide</p>
                <p class="survival-message">{survival_message}</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.button(
                "CONTINUE TO ANALYSIS", 
                type="primary",
                on_click=continue_to_main_app,
                use_container_width=False
            )


##########################################################################################################################
# --- Main App ---
##########################################################################################################################

else:
  
    st.title("🌍 Survivability Data Explorer")
        

    # --- Sidebar ---
    st.sidebar.header("🔍 Controls & Filters")
    search_term = st.sidebar.text_input("Search by State Name:", key="search_state") 
    unique_countries = ["All"] + sorted(list(results_df['country'].unique()))
    selected_country = st.sidebar.selectbox("Filter by Country:", unique_countries, key="filter_country")
    unique_continents = ["All"] + sorted(list(results_df['continent'].unique()))
    selected_continent = st.sidebar.selectbox("Filter by Continent:", unique_continents, key="filter_continent")

    # --- "What If" Scenario Controls (Pillar Weights) ---
    st.sidebar.markdown("---")
    st.sidebar.header("⚖️ Adjust Pillar Weights")
    use_custom_weights = st.sidebar.toggle("Enable Custom Pillar Weights & Ranking", value=False)

    if "w_p1_slider" not in st.session_state: st.session_state.w_p1_slider = 25
    if "w_p2_slider" not in st.session_state: st.session_state.w_p2_slider = 25
    if "w_p3_slider" not in st.session_state: st.session_state.w_p3_slider = 25
    if "w_p4_slider" not in st.session_state: st.session_state.w_p4_slider = 25

    # --- Pillar Weight Adjustment with Text Inputs and Automatic Fluctuation ---
    pillar_labels = ["Environmental", "Hazard", "Resource & Infrastructure", "Societal"]
    pillar_keys_in_session = ['weight_p1', 'weight_p2', 'weight_p3', 'weight_p4']

    # Initialize weights in session state if they don't exist
    if 'pillar_weights_initialized' not in st.session_state:
        for i, key in enumerate(pillar_keys_in_session):
            st.session_state[key] = 25.0  # Initial equal weight
        st.session_state.pillar_weights_initialized = True
        st.session_state.last_changed_key = None # To track which input was last manually changed

    def adjust_other_weights(changed_widget_key):
        """
        Adjusts other pillar weights when one is changed by the user.
        """
        new_val_changed = st.session_state[changed_widget_key]
        new_val_changed = max(0.0, min(100.0, new_val_changed)) # Clamp the input value

        # Update the session state for the changed key with the clamped value
        # This ensures the input box reflects the clamped value immediately if user typed out of bounds
        st.session_state[changed_widget_key] = new_val_changed
        
        st.session_state.last_changed_key = changed_widget_key # Mark which one initiated the change

        # Calculate sum needed for other pillars
        target_sum_for_others = 100.0 - new_val_changed
        
        other_keys = [k for k in pillar_keys_in_session if k != changed_widget_key]
        
        current_sum_of_others_in_boxes = sum(st.session_state[k] for k in other_keys)

        if target_sum_for_others < 0: # This shouldn't happen if new_val_changed is clamped to <=100
            target_sum_for_others = 0.0 

        if current_sum_of_others_in_boxes > 1e-6: # If other pillars had some weight
            scale_factor = target_sum_for_others / current_sum_of_others_in_boxes
            for k in other_keys:
                st.session_state[k] = max(0.0, min(100.0, st.session_state[k] * scale_factor))
        elif target_sum_for_others > 1e-6 and len(other_keys) > 0: # Others were zero, distribute equally
            equal_share = target_sum_for_others / len(other_keys)
            for k in other_keys:
                st.session_state[k] = max(0.0, min(100.0, equal_share))
        else: # Target for others is zero
            for k in other_keys:
                st.session_state[k] = 0.0
                

        final_weights_temp = [st.session_state[k] for k in pillar_keys_in_session]
        current_total = sum(final_weights_temp)
        
        if abs(current_total - 100.0) > 0.001: # If sum is not close enough to 100
            if current_total > 1e-6: # Avoid division by zero if all are zero somehow
                # Rescale all to sum to 100
                rescale_factor = 100.0 / current_total
                for k_idx, k_val in enumerate(pillar_keys_in_session):
                    st.session_state[k_val] = final_weights_temp[k_idx] * rescale_factor
            else: # If sum is zero, reset to defaults (e.g. if user set all to 0)
                for k_idx, k_val in enumerate(pillar_keys_in_session):
                    st.session_state[k_val] = 25.0

        for k in pillar_keys_in_session:
            st.session_state[k] = round(st.session_state[k], 2)


        final_sum_after_round = sum(st.session_state[k] for k in pillar_keys_in_session)
        discrepancy = 100.0 - final_sum_after_round
        if abs(discrepancy) > 0.001 : # Check if discrepancy is meaningful
            # Add discrepancy to the pillar user just changed, but clamp it
            adjusted_val_for_changed_key = st.session_state[changed_widget_key] + discrepancy
            st.session_state[changed_widget_key] = max(0.0, min(100.0, adjusted_val_for_changed_key))
        
    # Create number inputs, linking them to session state and the callback
    st.sidebar.number_input(f"Weight for {pillar_labels[0]} (%)", min_value=0.0, max_value=100.0, 
                            key=pillar_keys_in_session[0], step=1.0, format="%.2f", 
                            on_change=adjust_other_weights, args=(pillar_keys_in_session[0],))
    st.sidebar.number_input(f"Weight for {pillar_labels[1]} (%)", min_value=0.0, max_value=100.0, 
                            key=pillar_keys_in_session[1], step=1.0, format="%.2f",
                            on_change=adjust_other_weights, args=(pillar_keys_in_session[1],))
    st.sidebar.number_input(f"Weight for {pillar_labels[2]} (%)", min_value=0.0, max_value=100.0, 
                            key=pillar_keys_in_session[2], step=1.0, format="%.2f",
                            on_change=adjust_other_weights, args=(pillar_keys_in_session[2],))
    st.sidebar.number_input(f"Weight for {pillar_labels[3]} (%)", min_value=0.0, max_value=100.0, 
                            key=pillar_keys_in_session[3], step=1.0, format="%.2f",
                            on_change=adjust_other_weights, args=(pillar_keys_in_session[3],))


    # The actual weights are now directly from session_state keys
    weight_p1 = st.session_state[pillar_keys_in_session[0]]
    weight_p2 = st.session_state[pillar_keys_in_session[1]]
    weight_p3 = st.session_state[pillar_keys_in_session[2]]
    weight_p4 = st.session_state[pillar_keys_in_session[3]]

    current_sum_display = weight_p1 + weight_p2 + weight_p3 + weight_p4
    st.sidebar.markdown(f"**Current Total Weight: {current_sum_display:.2f}%**")
    if abs(current_sum_display - 100.0) > 0.1: # If sum is noticeably off 100
        st.sidebar.warning("Weights do not sum to 100%. Please adjust.")

    # Normalize for calculation 
    norm_weights = {
        'P1': weight_p1 / 100.0, # Divide by 100 as weights are percentages
        'P2': weight_p2 / 100.0,
        'P3': weight_p3 / 100.0,
        'P4': weight_p4 / 100.0,
    }
##########################################################################################################################
    # --- APPLYING FILTERS AND SEARCH  ---
##########################################################################################################################

    processed_df = results_df.copy()
    if selected_country != "All":
        processed_df = processed_df[processed_df['country'] == selected_country]
    if selected_continent != "All":
        processed_df = processed_df[processed_df['continent'] == selected_continent]
    if search_term: # This uses the search_term defined ONCE at the top of the sidebar
        processed_df = processed_df[processed_df['state'].str.contains(search_term, case=False, na=False)]

##########################################################################################################################
    # --- Deeper dive into weight controls  ---
##########################################################################################################################

    st.sidebar.markdown("---")
    st.sidebar.header("🔬 Advanced: Feature Weight Controls")
    use_custom_feature_weights = st.sidebar.toggle("Enable Individual Feature Weighting", value=False)

    if use_custom_feature_weights:
        # Store all feature weights in session state if not already there
        feature_weight_defaults = {}
        
        for pillar_name, features in features_dict.items():
            st.sidebar.subheader(f"{pillar_name.split(':')[0]}")
            for feature_name, properties in features.items():
                feature_key = f"weight_{feature_name}"
                
                # Initialize with default weight of 1.0 if not in session state
                if feature_key not in st.session_state:
                    st.session_state[feature_key] = 1.0
                    feature_weight_defaults[feature_key] = 1.0
                
                # Use more compact format for feature names in the UI
                display_name = feature_name.replace('_', ' ').replace('log ', '').title()
                
                st.sidebar.slider(
                    f"{display_name}",
                    min_value=0.0, 
                    max_value=2.0, 
                    value=st.session_state[feature_key],
                    key=feature_key,
                    step=0.1,
                    help=f"Weight for {display_name} (default: 1.0)"
                )
        
        # Add a reset button
        if st.sidebar.button("Reset Feature Weights"):
            for feature_key in feature_weight_defaults:
                st.session_state[feature_key] = feature_weight_defaults[feature_key]

##########################################################################################################################
    # --- Average Score Viewer ---
##########################################################################################################################

    st.sidebar.subheader("📊 Average Scores")
    avg_scope_options = ["Selected Filter", "Specific Country", "Specific Continent", "Global"]
    avg_scope = st.sidebar.selectbox("Calculate averages for:", avg_scope_options, key="avg_scope")

    df_for_avg = pd.DataFrame() 

    if avg_scope == "Selected Filter":
        if not processed_df.empty:
            df_for_avg = processed_df
            st.sidebar.write(f"Averages for current selection ({len(df_for_avg)} states)")
        else:
            st.sidebar.warning("No data in current selection to average.")
    elif avg_scope == "Specific Country":
        # Use the same unique_countries list defined for the filter dropdown
        specific_country_avg = st.sidebar.selectbox("Select Country for Average:", unique_countries, index=0, key="avg_country")
        if specific_country_avg != "All":
            df_for_avg = results_df[results_df['country'] == specific_country_avg]
        else: 
            df_for_avg = results_df
    elif avg_scope == "Specific Continent":
        # Use the same unique_continents list defined for the filter dropdown
        specific_continent_avg = st.sidebar.selectbox("Select Continent for Average:", unique_continents, index=0, key="avg_continent")
        if specific_continent_avg != "All":
            df_for_avg = results_df[results_df['continent'] == specific_continent_avg]
        else: 
            df_for_avg = results_df
    elif avg_scope == "Global":
        df_for_avg = results_df

    if not df_for_avg.empty:
        score_columns_for_avg = ['Final_Survivability_Score', 'Pillar 1: Environmental Stability_score', 
                                'Pillar 2: Hazard Exposure_score', 'Pillar 3: Resource Availability & Infrastructure_score', 
                                'Pillar 4: Societal Stability & Health Systems_score']
        existing_score_cols_for_avg = [col for col in score_columns_for_avg if col in df_for_avg.columns]
        if existing_score_cols_for_avg:
            avg_scores = df_for_avg[existing_score_cols_for_avg].mean().round(2)
            
            display_names = {
                'Final_Survivability_Score': 'Final Score',
                'Pillar 1: Environmental Stability_score': 'Environmental',
                'Pillar 2: Hazard Exposure_score': 'Hazard',
                'Pillar 3: Resource Availability & Infrastructure_score': 'Resources',
                'Pillar 4: Societal Stability & Health Systems_score': 'Societal'
            }
            
            # Create a DataFrame with two columns
            metrics_df = pd.DataFrame({
                'Metric': [display_names.get(col, col) for col in avg_scores.index],
                'Value': avg_scores.values
            })
            
            st.sidebar.dataframe(metrics_df, hide_index=True)
        else:
            st.sidebar.warning("No score columns found to average.")

##########################################################################################################################
    # --- Pillar Score Column Names ---
##########################################################################################################################

    pillar_col_map = {
        'P1': 'Pillar 1: Environmental Stability_score', 
        'P2': 'Pillar 2: Hazard Exposure_score',
        'P3': 'Pillar 3: Resource Availability & Infrastructure_score', 
        'P4': 'Pillar 4: Societal Stability & Health Systems_score'
    }
    pillar_score_cols_list = list(pillar_col_map.values())


    missing_pillar_cols_for_calc = [p_col for p_col in pillar_score_cols_list if p_col not in processed_df.columns]
    if not missing_pillar_cols_for_calc:
        temp_processed_df = processed_df.copy()
        
        # First, calculate weighted feature scores if using custom feature weights
        if use_custom_feature_weights:
            for pillar_name, features in features_dict.items():
                weighted_feature_scores = []
                feature_weights_sum = 0
                
                for feature_name, properties in features.items():
                    feature_norm_col = f'{feature_name}_norm'
                    if feature_norm_col in processed_df.columns:
                        # Get the weight for this feature from session state
                        feature_key = f"weight_{feature_name}"
                        feature_weight = st.session_state.get(feature_key, 1.0)
                        
                        if feature_weight > 0:
                            weighted_feature_scores.append(processed_df[feature_norm_col] * feature_weight)
                            feature_weights_sum += feature_weight
                
                pillar_score_col = f'{pillar_name}_score'
                if weighted_feature_scores and feature_weights_sum > 0:
                    temp_processed_df[pillar_score_col] = sum(weighted_feature_scores) / feature_weights_sum
        
        # Then apply pillar weights as before
        for p_col in pillar_score_cols_list:
            temp_processed_df[p_col] = pd.to_numeric(temp_processed_df[p_col], errors='coerce').fillna(0)

        temp_processed_df['Custom_Final_Score'] = (
            temp_processed_df[pillar_col_map['P1']] * norm_weights['P1'] +
            temp_processed_df[pillar_col_map['P2']] * norm_weights['P2'] +
            temp_processed_df[pillar_col_map['P3']] * norm_weights['P3'] +
            temp_processed_df[pillar_col_map['P4']] * norm_weights['P4']
        )
        
        temp_processed_df['Custom_Rank'] = temp_processed_df['Custom_Final_Score'].rank(method='dense', ascending=False).astype(int)
        if 'Original_Rank' in temp_processed_df.columns:
            temp_processed_df['Rank_Change'] = temp_processed_df['Original_Rank'] - temp_processed_df['Custom_Rank']
        processed_df = temp_processed_df


##########################################################################################################################
    # --- Main Area for Display ---
##########################################################################################################################

    st.header("📄 Survivability Data Table")
    st.write(f"Displaying {len(processed_df)} records. You can change pillar weights by turning 'Enable Custom Weights'  ON.")

    base_columns = ['state', 'country', 'continent']
    default_score_columns = []
    if 'Final_Survivability_Score' in processed_df.columns and 'Original_Rank' in processed_df.columns:
        default_score_columns = ['Final_Survivability_Score', 'Original_Rank']

    custom_score_columns = []
    if 'Custom_Final_Score' in processed_df.columns and 'Custom_Rank' in processed_df.columns and 'Rank_Change' in processed_df.columns :
        custom_score_columns = ['Custom_Final_Score', 'Custom_Rank', 'Rank_Change']


    columns_to_display_in_table = base_columns.copy()
    sort_by_column = None

    if use_custom_weights:
        columns_to_display_in_table.extend(custom_score_columns)
        if 'Final_Survivability_Score' in processed_df.columns and 'Final_Survivability_Score' not in columns_to_display_in_table:
            columns_to_display_in_table.append('Final_Survivability_Score')
        if 'Original_Rank' in processed_df.columns and 'Original_Rank' not in columns_to_display_in_table:
            columns_to_display_in_table.append('Original_Rank')
        sort_by_column = 'Custom_Rank' if 'Custom_Rank' in processed_df.columns else None
    else:
        columns_to_display_in_table.extend(default_score_columns)
        sort_by_column = 'Original_Rank' if 'Original_Rank' in processed_df.columns else None

    columns_to_display_in_table.extend(pillar_score_cols_list)
    final_columns_for_table = [col for col in columns_to_display_in_table if col in processed_df.columns]


    column_configuration = {}
    for col_name in final_columns_for_table:
        display_label = col_name.replace("_", " ").title() 

        if col_name.startswith("Pillar") and "score" in col_name.lower(): # More robust check for pillar scores
            column_configuration[col_name] = st.column_config.NumberColumn(
                label=display_label,
                format="%.4f"  # Apply 4 decimal place formatting
            )
        # Then check for Final or Custom Final scores
        elif "Final_Score" in col_name or "Custom_Final_Score" in col_name or "Final_Survivability_Score" in col_name: # Catches your main summary scores
            column_configuration[col_name] = st.column_config.NumberColumn(
                label=display_label,
                format="%.4f"  # Apply 4 decimal place formatting
            )
        # Then check for Rank columns
        elif "_Rank" in col_name or "Rank_Change" == col_name:
            column_configuration[col_name] = st.column_config.NumberColumn(
                label=display_label,
                format="%d"  # Integer format for ranks
            )
        # Default to TextColumn for others (like state, country, continent)
        else:
            column_configuration[col_name] = st.column_config.TextColumn(
                label=display_label
            )

    if not processed_df.empty:
        display_df = processed_df[final_columns_for_table].copy()
        if sort_by_column and sort_by_column in display_df.columns:
            display_df = display_df.sort_values(by=sort_by_column, ascending=True)
        
        
        st.dataframe(
            display_df,
            height=500,
            use_container_width=True,
            column_config=column_configuration,
            hide_index=True
        )
    else:
        st.write("No data to display based on current filters.")

##########################################################################################################################
    # --- Top & Bottom Performers ---
##########################################################################################################################


    st.markdown("---")
    st.header("🏆 Top & Bottom Performers")
    if not processed_df.empty:
        rank_options = ['Final_Survivability_Score']
        if use_custom_weights and 'Custom_Final_Score' in processed_df.columns:
            rank_options.insert(0, 'Custom_Final_Score')
        rank_options.extend(pillar_score_cols_list)

        valid_rank_options = [opt for opt in rank_options if opt in processed_df.columns]

        if valid_rank_options:
            rank_by_col = st.selectbox("Rank by:", valid_rank_options, key="rank_by_select")
            num_n = st.slider("Number to show:", 3, 15, 5, key="num_n_performers")

            col1, col2 = st.columns(2)
            with col1:
                st.subheader(f"Top {num_n} Performers")
                top_n_df = processed_df.nlargest(num_n, rank_by_col)[['state', 'country', rank_by_col]]
                st.dataframe(top_n_df, hide_index=True, use_container_width=True)
            with col2:
                st.subheader(f"Bottom {num_n} Performers")
                bottom_n_df = processed_df.nsmallest(num_n, rank_by_col)[['state', 'country', rank_by_col]]
                st.dataframe(bottom_n_df, hide_index=True, use_container_width=True)
        else:
            st.warning("No valid score columns available for ranking.")
    else:
        st.info("Filter to see top/bottom performers.")
    if st.checkbox("Show score analysis"):

        st.markdown("---")
        st.header("📊 Score Distributions")
        if not processed_df.empty:
            score_dist_options = ['Final_Survivability_Score']
            if use_custom_weights and 'Custom_Final_Score' in processed_df.columns:
                score_dist_options.insert(0, 'Custom_Final_Score') # Put custom first if active
            

            if 'pillar_score_cols_list' in locals() or 'pillar_score_cols_list' in globals():
                score_dist_options.extend(pillar_score_cols_list) 
            else:

                if 'features_dict' in locals() or 'features_dict' in globals():
                    temp_pillar_score_cols = [f"{pkey}_score" for pkey in features_dict.keys()]
                    score_dist_options.extend(temp_pillar_score_cols)


            valid_score_dist_options = [opt for opt in score_dist_options if opt in processed_df.columns and pd.to_numeric(processed_df[opt], errors='coerce').notna().any()]


            if valid_score_dist_options:
                selected_score_for_dist = st.selectbox(
                    "Select score to see distribution:", 
                    valid_score_dist_options,
                    key="dist_score_select" # Added a unique key
                )
                

                data_series = pd.to_numeric(processed_df[selected_score_for_dist], errors='coerce').dropna()
                
                if not data_series.empty:
                    hist_data = [data_series.tolist()]
                    group_labels = [selected_score_for_dist.replace('_', ' ').title()] # Name of the data series

                    # Create distribution plot with KDE curve only
                    fig_dist = ff.create_distplot(
                        hist_data, 
                        group_labels, 
                        show_hist=False,  # Set to False to only show the KDE curve
                        show_rug=False,   # Set to False to hide the rug plot
                        colors=['#636EFA'] # Optional: set a color for the curve
                    )
                    
                    fig_dist.update_layout(
                        title_text=f"Density Curve for {selected_score_for_dist.replace('_', ' ').title()}",
                        xaxis_title=selected_score_for_dist.replace('_', ' ').title(),
                        yaxis_title="Density"
                    )
                    st.plotly_chart(fig_dist, use_container_width=True)
                    st.caption("This curve shows the estimated probability density of the selected score. Higher peaks indicate where scores are more concentrated.")

                else:
                    st.warning(f"No valid numeric data to plot for '{selected_score_for_dist}' after removing NaNs.")
            else:
                st.warning("No valid score columns available for distribution plots.")
        else:
            st.info("Filter data to see score distributions.")

        st.markdown("---")
        st.header("🔗 Pillar Score Correlations")
        if not processed_df.empty and len(pillar_score_cols_list) > 1:
            # Ensure only existing pillar score columns are used
            valid_pillar_cols_for_corr = [col for col in pillar_score_cols_list if col in processed_df.columns]
            if len(valid_pillar_cols_for_corr) > 1:
                corr_matrix = processed_df[valid_pillar_cols_for_corr].corr()
                fig_corr = px.imshow(corr_matrix, text_auto=".2f", aspect="auto",
                                    color_continuous_scale='RdBu_r', range_color=[-1,1],
                                    title="Correlation Matrix of Pillar Scores")
                st.plotly_chart(fig_corr, use_container_width=True)
                st.caption("This shows how different pillar scores relate to each other. Values close to 1 or -1 indicate strong positive or negative correlations, respectively. Values close to 0 indicate weak correlation.")
            else:
                st.warning("Not enough pillar score columns available for correlation analysis.")
        else:
            st.info("Filter to see pillar score correlations.")

##########################################################################################################################
    # --- Individual State Deep Dive ---
##########################################################################################################################

    st.markdown("---")
    st.header("🔍 Individual State Deep Dive")

    if not processed_df.empty:
        # Populate selectbox with states from the currently filtered DataFrame

        if 'state' in processed_df.columns:
            state_list_for_deep_dive = sorted(processed_df['state'].unique().tolist())
            if state_list_for_deep_dive:
                selected_state_deep_dive = st.selectbox(
                    "Select a State for Detailed Analysis:",
                    options=[""] + state_list_for_deep_dive,  # Add an empty option for no selection
                    index=0, # Default to no selection
                    key="deep_dive_state_select"
                )

                if selected_state_deep_dive:
                    
                    state_data = processed_df[processed_df['state'] == selected_state_deep_dive].iloc[0].copy()
                    for col in state_data.index:
                        if "score" in col.lower() or "index" in col.lower(): # Heuristic for scores/indices
                            state_data[col] = pd.to_numeric(state_data[col], errors='coerce')
                    
                    with st.expander(f"Deep Dive Analysis for: {selected_state_deep_dive}", expanded=True):
                        st.subheader("Overall Scores:")
                        cols1, cols2 = st.columns(2)
                        with cols1:
                            if 'Final_Survivability_Score' in state_data:
                                st.metric("Original Final Score", f"{state_data.get('Final_Survivability_Score', np.nan):.4f}", delta_color="off")
                            if use_custom_weights and 'Custom_Final_Score' in state_data:
                                st.metric("Custom Final Score (Current Weights)", f"{state_data.get('Custom_Final_Score', np.nan):.4f}", delta_color="off")
                        with cols2:
                            if 'Original_Rank' in state_data:
                                st.metric("Original Rank", f"{state_data.get('Original_Rank', np.nan):.0f}", delta_color="off")
                            if use_custom_weights and 'Custom_Rank' in state_data:
                                st.metric("Custom Rank (Current Weights)", f"{state_data.get('Custom_Rank', np.nan):.0f}", delta_color="off")
                        
                        st.markdown("---")
                        
                        st.subheader("Pillar Details:")
                        
                        pillar_display_names = {
                            'Pillar 1: Environmental Stability': 'Environmental Stability',
                            'Pillar 2: Hazard Exposure': 'Hazard Exposure',
                            'Pillar 3: Resource Availability & Infrastructure': 'Resource Availability & Infrastructure',
                            'Pillar 4: Societal Stability & Health Systems': 'Societal Stability & Health Systems'
                        }
                        
                        pillar_tabs = st.tabs([f"Pillar {i+1}" for i in range(len(features_dict))])
                        
                        state_raw_data = df[df['state'] == selected_state_deep_dive]
                        
                        pillar_tab_labels = [key.split(':')[-1].strip() for key in DEEP_DIVE_FEATURE_INFO.keys()] # Gets cleaner names like "Environmental Stability"
                        pillar_tabs = st.tabs(pillar_tab_labels)


                        for i, (pillar_key_from_deep_dive_info, features_list_for_deep_dive) in enumerate(DEEP_DIVE_FEATURE_INFO.items()):
                            with pillar_tabs[i]:

                                
                                corresponding_pillar_score_col = None
                                for p_key, p_val_col_name in pillar_col_map.items(): # pillar_col_map from your custom score calculation
                                    if pillar_key_from_deep_dive_info == p_val_col_name.replace("_score", ""):
                                        corresponding_pillar_score_col = p_val_col_name
                                        break
                                
                                pillar_score_display_name = pillar_key_from_deep_dive_info # Use the full name from DEEP_DIVE_FEATURE_INFO

                                if corresponding_pillar_score_col and corresponding_pillar_score_col in state_data:
                                    pillar_score = state_data.get(corresponding_pillar_score_col)
                                    if pd.notna(pillar_score):
                                        st.metric(f"{pillar_score_display_name} Score", f"{pd.to_numeric(pillar_score, errors='coerce'):.4f}")
                                    else:
                                        st.metric(f"{pillar_score_display_name} Score", "N/A")
                                else:
                                    st.metric(f"{pillar_score_display_name} Score", "N/A (column not found)")
                                
                                st.markdown("---")
                                st.subheader("Contributing Variables:")
                                
                                data_for_chart = []
                                display_raw_and_norm_stats = []

                                for feat_info in features_list_for_deep_dive:
                                    raw_col_name = feat_info['raw_col']
                                    norm_col_name = feat_info['norm_col']
                                    feature_label = feat_info['label']

                                    # Get raw value from 'df' (df_states.csv) for the selected state
                                    raw_value_from_df_states = "N/A"
                                    if not state_raw_data.empty and raw_col_name in state_raw_data.columns: # state_raw_data is from df_states.csv
                                        val = state_raw_data[raw_col_name].iloc[0]
                                        raw_value_from_df_states = f"{pd.to_numeric(val, errors='coerce'):.2f}" if pd.notna(val) and isinstance(val, (int, float)) else str(val)
                                    
                                    # Get normalized value from 'state_data' (which is a row from processed_df, derived from results_df)
                                    norm_value_state = state_data.get(norm_col_name, np.nan)
                                    norm_value_state_num = pd.to_numeric(norm_value_state, errors='coerce')
                                    
                                    display_raw_and_norm_stats.append({
                                        "Variable": feature_label,
                                        "Raw Value": raw_value_from_df_states,
                                        "Normalized Score (0-1) and Inverted if lower is better": f"{norm_value_state_num:.4f}" if pd.notna(norm_value_state_num) else "N/A"
                                    })

                                    # Prepare data for the comparison chart using the NORMALIZED score
                                    if pd.notna(norm_value_state_num) and \
                                    norm_col_name in global_avg_norm_scores_for_deep_dive and \
                                    pd.notna(global_avg_norm_scores_for_deep_dive[norm_col_name]):
                                        
                                        data_for_chart.append({'Feature': feature_label, 'Score': norm_value_state_num, 'Comparison': selected_state_deep_dive})
                                        data_for_chart.append({'Feature': feature_label, 'Score': global_avg_norm_scores_for_deep_dive[norm_col_name], 'Comparison': 'Global Average'})
        
                                if display_raw_and_norm_stats:
                                    st.table(pd.DataFrame(display_raw_and_norm_stats).set_index("Variable"))
                                
                                if data_for_chart:
                                    chart_df_deep_dive = pd.DataFrame(data_for_chart)
                                    try:
                                        fig_deep_dive = px.bar(chart_df_deep_dive, x='Feature', y='Score', color='Comparison',
                                                            barmode='group', text_auto='.3f',
                                                            title=f"Normalized Scores vs. Global Average ({pillar_score_display_name})")
                                        fig_deep_dive.update_layout(yaxis_title="Normalized Score (0-1, higher is better)",
                                                                xaxis_title=None,
                                                                legend_title_text='Comparing Against')
                                        fig_deep_dive.update_traces(textposition='outside')
                                        st.plotly_chart(fig_deep_dive, use_container_width=True)
                                    except Exception as e:
                                        st.error(f"Could not generate comparison chart for {pillar_score_display_name}: {e}")
                                elif selected_state_deep_dive: # Only show this if a state is selected but no chart data
                                    st.caption(f"Not enough normalized data available in 'results_df' to generate comparison chart for {pillar_score_display_name}.")
                                st.markdown("---") # Separator after each pillar's content
                        

##########################################################################################################################
    # --- Map Display ---
##########################################################################################################################

    st.header("🗺️ Survivability Map")
    map_score_options = []
    if use_custom_weights and 'Custom_Final_Score' in processed_df.columns:
        map_score_options.append('Custom_Final_Score')
    if 'Final_Survivability_Score' in processed_df.columns:
        map_score_options.append('Final_Survivability_Score')
    map_score_options.extend(pillar_score_cols_list)
    valid_map_score_options = [opt for opt in map_score_options if opt in processed_df.columns and processed_df[opt].isnull().sum() < len(processed_df)]

    if valid_map_score_options:
        default_map_color_index = 0
        if use_custom_weights and 'Custom_Final_Score' in valid_map_score_options:
            default_map_color_index = valid_map_score_options.index('Custom_Final_Score')
        elif 'Final_Survivability_Score' in valid_map_score_options:
            default_map_color_index = valid_map_score_options.index('Final_Survivability_Score')
        elif valid_map_score_options: # a fallback if previous conditions aren't met but list isn't empty
            default_map_color_index = 0


        map_color_column = st.selectbox(
            "Color map by:",
            valid_map_score_options,
            key="map_color_selection",
            index=default_map_color_index
        )

        if not processed_df.empty and map_color_column in processed_df.columns:
            if 'latitude' in processed_df.columns and 'longitude' in processed_df.columns:
                plot_map_df = processed_df.copy()
                plot_map_df[map_color_column] = pd.to_numeric(plot_map_df[map_color_column], errors='coerce')
                plot_map_df.dropna(subset=[map_color_column, 'latitude', 'longitude'], inplace=True)

                if not plot_map_df.empty:
                    map_title_text = map_color_column.replace('_',' ').title()
                    st.write(f"Displaying states as points, colored by **{map_title_text}**.")
                    
                    # Check for non-positive values if using size aesthetic based on the color column
                    size_aesthetic = None
                    if plot_map_df[map_color_column].min() > 0:
                        size_aesthetic = map_color_column

                    try:
                        fig = px.scatter_geo(
                            plot_map_df,
                            lat='latitude',
                            lon='longitude',
                            color=map_color_column,
                            hover_name='state',
                            hover_data={'country': True, 'continent': True, map_color_column: ':.2f'},
                            size=size_aesthetic, 
                            size_max=15,
                            projection="natural earth",
                            color_continuous_scale=px.colors.sequential.Viridis, 
                            title=f"Global Survivability - {map_title_text}"
                        )
                        fig.update_layout(margin={"r":0,"t":40,"l":0,"b":0}) 
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.error(f"Error generating point map: {e}")
                else:
                    st.warning(f"No valid data to plot on map for '{map_color_column}' after removing NaNs.")
            else:
                st.warning("Map display requires 'latitude' and 'longitude' columns.")
        else:
            st.warning("No data to display on map or selected color column missing.")
    else:
        st.warning("No valid score columns available for map display.")

##########################################################################################################################
    # --- State Similarity Explorer ---
##########################################################################################################################

    def state_similarity_explorer(pca_result, df):
        
        selected_state = st.selectbox(
            "Select a state to find similar regions:",
            options=df['state'].tolist()
        )
        
        n_similar = st.slider("Number of similar states to show", 5, 20, 10)
        
        # Get the PCA coordinates of the selected state
        state_idx = df[df['state'] == selected_state].index[0]
        state_coords = pca_result[state_idx]
        
        # Calculate Euclidean distances to all other states
        distances = np.sqrt(np.sum((pca_result - state_coords)**2, axis=1))
        
        # Get the indices of the most similar states (excluding the state itself)
        similar_indices = np.argsort(distances)[1:n_similar+1]
        similar_states = df.iloc[similar_indices]
        
        # Create a dataframe with distance and state info
        similar_df = pd.DataFrame({
            'State': similar_states['state'],
            'Country': similar_states['country'],
            'Continent': similar_states['continent'],
            'Survivability Score': similar_states['Final_Survivability_Score'],
            'Similarity (lower is better)': distances[similar_indices]
        })
        
        st.write(f"States most similar to {selected_state} based on PCA:")
        st.dataframe(similar_df)
        
        # Radar chart comparing the selected state with top 3 most similar
        top3_similar = similar_states.iloc[:3]
        radar_data = []
        
        selected_data = df[df['state'] == selected_state]
        
        feature_cols =[
       'avg_temp_celsius_norm', 'elevation_m_norm',
       'rainy_days_percentage_norm',
       'min_dist_to_most_dangerous_volcano_km_norm',
       'log_min_dist_to_nuclear_plant_km_norm', 'log_earthquake_events_norm',
       'log_tsunami_events_norm', 'log_volcano_events_norm',
       'flood_severity_score_norm', 'ecological_threat_index_norm',
       'arable_land_percentage_norm', 'agricultural_land_percentage_norm',
       'clean_water_percentage_norm', 'log_avg_precip_mm_norm',
       'log_electricity_access_percentage_norm',
       'Cause_of_death_communicable_percentage_norm',
       'log_pop_density_km2_norm', 'peace_index_norm',
       'physicians_per_1k_norm', 'hosp_beds_per_1k_norm','log_humidity_percentage_norm',]
        fig = go.Figure()
        
        # Add the selected state
        fig.add_trace(go.Scatterpolar(
            r=selected_data[feature_cols].values.flatten(),
            theta=feature_cols,
            fill='toself',
            name=selected_state
        ))
        
        # Add top 3 similar states
        for i, (_, row) in enumerate(top3_similar.iterrows()):
            fig.add_trace(go.Scatterpolar(
                r=row[feature_cols].values,
                theta=feature_cols,
                fill='toself',
                name=f"{row['state']} ({i+1})"
            ))
        
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True)),
            showlegend=True,
            title="Feature Comparison with Similar States"
        )
        
        st.plotly_chart(fig)

    st.markdown("---")
    st.header("🔍 Find Similar States ") 
    st.markdown("""
    This tool helps you find states or provinces that have a similar overall profile to a selected location. 
    'Similarity' is determined by comparing their characteristics across many survivability-related features, 
    condensed into a multi-dimensional space using Principal Component Analysis (PCA). 
    States closer in this space are considered more alike in their overall survivability profile.
    """)

    if st.checkbox("Run State Similarity Analysis", key="run_similarity_analysis"):
        # 1. Get features for PCA (same as before)
        pca_features = []
        for pillar, features in features_dict.items(): # Assuming features_dict is defined
            for feature_name in features.keys():
                if feature_name in results_df.columns: # Ensure features are in results_df
                    pca_features.append(feature_name)
        
        if len(pca_features) > 1:
            # Ensure all pca_features are numeric and handle NaNs before scaling
            pca_data = results_df[pca_features].copy()
            for col in pca_features:
                pca_data[col] = pd.to_numeric(pca_data[col], errors='coerce')
            
            # 2. Scale the data (same as before)
            pca_scaler = MinMaxScaler() 
            df_scaled_for_similarity = pd.DataFrame(
                pca_scaler.fit_transform(pca_data),
                columns=pca_features
            )
            

            pca_temp = PCA(n_components=None, random_state=42)
            pca_temp.fit(df_scaled_for_similarity)
            cum_sum_variance = np.cumsum(pca_temp.explained_variance_ratio_)
            n_components_for_80_variance = np.argmax(cum_sum_variance >= 0.80) + 1
            n_components_to_use = max(2, n_components_for_80_variance) # Ensure at least 2            
            pca = PCA(n_components=n_components_to_use, random_state=42)
            pca_result_for_similarity = pca.fit_transform(df_scaled_for_similarity)
            
            state_similarity_explorer(pca_result_for_similarity, results_df) # Pass results_df for metadata
                                                                        # and the correct pca_result
        else:
            st.error("Not enough valid features found for similarity analysis. Please check your data.")
    else:
        st.info("Tick the checkbox above to run the State Similarity Analysis. This might take a moment.")

##########################################################################################################################
    # --- Predict Survivability for Your Imaginary Location ---
##########################################################################################################################




    st.markdown("---")
    st.header("🌍 Predict Survivability for Your Imaginary Location")

    if predictor_model and model_scaler and model_feature_names:
        st.markdown("""
        Enter the characteristics of your location below in their natural scale (e.g., actual temperature in Celsius, number of events, distances in km, percentages as 0-100).
        The app will apply necessary transformations (like logging) before prediction.
        The suggested default values and ranges are based on the distribution in the original dataset.
        """)
        

        user_input_values = {} # This will store the raw values from st.number_input

        # --- Prepare feature_stats from the RAW data DataFrame (df from df_states.csv) ---
        # This dictionary will help set defaults and ranges for st.number_input widgets.
        # It maps the model_feature_name to stats derived from its raw equivalent.
        feature_stats_for_inputs = {}
        if df is not None:
            for model_feat_name in model_feature_names:
                raw_equivalent_name = model_feat_name
                if model_feat_name.startswith("log_"):
                    raw_equivalent_name = model_feat_name[4:] # e.g., 'earthquake_events' from 'log_earthquake_events'
                
                if raw_equivalent_name in df.columns:
                    series = pd.to_numeric(df[raw_equivalent_name], errors='coerce').dropna()
                    if not series.empty:
                        # For features that will be log-transformed, ensure min_value for input is at least 0
                        min_val_for_input = 0.0 if model_feat_name.startswith("log_") else series.min()
                        feature_stats_for_inputs[model_feat_name] = {
                            'min': min_val_for_input,
                            'max': series.max(),
                            'mean': series.mean(),
                            'user_label': raw_equivalent_name.replace('_', ' ').title() # Label for user
                        }
                    else: # Fallback if series is empty
                        feature_stats_for_inputs[model_feat_name] = {'min': 0.0, 'max': 1000.0, 'mean': 50.0, 'user_label': raw_equivalent_name.replace('_', ' ').title()}
                else:
                    # Fallback if the raw equivalent column isn't found in df (from df_states.csv)
                    st.warning(f"Raw data column '{raw_equivalent_name}' for model feature '{model_feat_name}' not found in df_states.csv. Using generic input ranges.")
                    default_label = model_feat_name[4:].replace('_', ' ').title() if model_feat_name.startswith("log_") else model_feat_name.replace('_', ' ').title()
                    feature_stats_for_inputs[model_feat_name] = {'min': 0.0, 'max': 1000.0, 'mean': 50.0, 'user_label': default_label}
        else:
            st.warning("df_states.csv not loaded. Using generic input ranges for predictor.")
            for model_feat_name in model_feature_names:
                default_label = model_feat_name[4:].replace('_', ' ').title() if model_feat_name.startswith("log_") else model_feat_name.replace('_', ' ').title()
                feature_stats_for_inputs[model_feat_name] = {'min': 0.0, 'max': 1000.0, 'mean': 50.0, 'user_label': default_label}


        # Create a reverse map: model_feature_name -> pillar_display_name for grouping inputs
        feature_to_pillar_map_display = {}
        for pillar_disp_name, feats_in_pillar_dict in features_dict.items(): # Using your main features_dict
            for feat_key_in_dict in feats_in_pillar_dict.keys(): # These keys ARE model_feature_names
                feature_to_pillar_map_display[feat_key_in_dict] = pillar_disp_name
        
        pillars_for_input_ui = list(features_dict.keys())

        # Create input fields, grouped by pillar
        for pillar_disp_name in pillars_for_input_ui:
            # Only create expander if there are features for this pillar in model_feature_names
            features_in_this_pillar_for_model = [
                mfn for mfn in model_feature_names if feature_to_pillar_map_display.get(mfn) == pillar_disp_name
            ]
            
            if features_in_this_pillar_for_model:
                with st.expander(f"Inputs for {pillar_disp_name}", expanded=(pillar_disp_name == pillars_for_input_ui[0])):
                    for model_feature_name in features_in_this_pillar_for_model:
                        stats = feature_stats_for_inputs.get(model_feature_name)
                        user_display_label = stats['user_label']
                        if model_feature_name.startswith("log_"):
                            user_display_label += " (will be log-transformed)"
                        
                        # Determine a reasonable step
                        step_val = 1.0
                        stat_max_val = float(stats['max'])
                        stat_min_val = float(stats['min'])

                        if "percentage" in user_display_label.lower() or \
                        ((stat_max_val - stat_min_val) <= 10 and (stat_max_val - stat_min_val) > 0):
                            step_val = 0.1
                        elif (stat_max_val - stat_min_val) <= 1 : # for indices that are already 0-1 or very small range
                            step_val = 0.01
                        
                        # Use a unique key for each input widget based on the model feature name
                        input_key = f"predict_input_{model_feature_name}"
                        
                        user_input_values[model_feature_name] = st.number_input(
                            label=user_display_label,
                            min_value=float(stat_min_val),
                            max_value=float(stat_max_val) if pd.notna(stat_max_val) and stat_max_val > stat_min_val else float(stat_min_val + 1000), # Ensure max > min
                            value=float(stats['mean']),
                            step=step_val,
                            key=input_key,
                            format="%.4f" 
                        )





    if st.button("🚀 Predict Score for Imaginary Location"): # Updated button label
        if not (predictor_model  and model_scaler and model_feature_names):
            st.error("Prediction assets not loaded. Cannot predict.")
        else:
            ml_model_inputs = {}
            error_in_ml_input = False
            for model_feature_name in model_feature_names: # These are the names model expects
                raw_value = user_input_values.get(model_feature_name) # user_input_values stores what user typed for that conceptual feature

                if raw_value is None:
                    st.error(f"Internal error: Missing input for {model_feature_name} for ML model prep.")
                    error_in_ml_input = True
                    break
                
                if model_feature_name.startswith("log_"):
                    if raw_value < 0:
                        # Get user-friendly label from feature_stats_for_inputs if available
                        display_label_info = feature_stats_for_inputs.get(model_feature_name, {})
                        user_friendly_label = display_label_info.get('user_label', model_feature_name[4:].replace('_',' ').title())
                        st.error(f"Value for '{user_friendly_label}' must be non-negative for log transformation. You entered: {raw_value}")
                        error_in_ml_input = True
                        break
                    ml_model_inputs[model_feature_name] = np.log1p(raw_value)
                else:
                    ml_model_inputs[model_feature_name] = raw_value
            
            predicted_final_score = np.nan # Initialize

            if not error_in_ml_input:
                input_df_for_ml = pd.DataFrame([ml_model_inputs])[model_feature_names]
          
                input_scaled_np = model_scaler.transform(input_df_for_ml)
                
                predicted_score_array = predictor_model.predict(input_scaled_np)
                predicted_final_score = predicted_score_array[0]
                st.subheader(f"Predicted Final Survivability Score: {predicted_final_score:.4f}")
         
                score_quantiles = results_df['Final_Survivability_Score'].quantile([0.25, 0.5, 0.75]).to_dict()
                qualitative_assessment = "Average"
                result_color = "#f1c40f"
                if pd.notna(predicted_final_score):
                    if predicted_final_score >= score_quantiles.get(0.75, results_df['Final_Survivability_Score'].max()): qualitative_assessment, result_color = "Very High Potential!", "#2ecc71"
                    elif predicted_final_score >= score_quantiles.get(0.50, results_df['Final_Survivability_Score'].median()): qualitative_assessment, result_color = "Good Potential.", "#27ae60"
                    elif predicted_final_score >= score_quantiles.get(0.25, results_df['Final_Survivability_Score'].min()): qualitative_assessment, result_color = "Moderate Potential.", "#f39c12"
                    else: qualitative_assessment, result_color = "Low Potential.", "#e74c3c"
                    st.markdown(f"<h3 style='color:{result_color};'>{qualitative_assessment} </h3>", unsafe_allow_html=True)
                else: st.error("Could not generate a valid prediction.")

            st.markdown("---")
            st.subheader("Calculated Pillar Scores for Imaginary Location:")
            st.caption("These pillar scores are calculated by applying the index's normalization rules to your inputs.")

            # --- Part 2: Calculate Pillar Scores based on Index Methodology ---
            imaginary_country_normalized_features = {}
            all_features_processed_for_pillars = True

            for pillar_name_iter, features_in_pillar_iter in features_dict.items():
                for feature_name, properties in features_in_pillar_iter.items():
                    # Get the raw value that the user inputted for this conceptual feature.
                    # The key in user_input_values is feature_name (e.g. 'log_earthquake_events' or 'avg_temp_celsius')
                    # The value user_input_values[feature_name] is the value typed by user for the label.
                    # If label was "Earthquake Events" for feature_name 'log_earthquake_events', this value is raw number of EQs.
                    
                    user_typed_value = user_input_values.get(feature_name)
                    if user_typed_value is None:
                        st.error(f"Internal error: Missing input for feature '{feature_name}' when calculating pillar scores.")
                        all_features_processed_for_pillars = False
                        break
                    
                    # This 'value_to_normalize' is the one on the scale defined by features_dict keys
                    # (e.g., if feature_name is 'log_X', then this is log(1+user_typed_value_for_X))
                    value_to_normalize = 0.0
                    if feature_name.startswith("log_"):
                        if user_typed_value < 0: # Should have been caught by ML input check, but double check
                            # This error message refers to the user-facing label
                            raw_label_part = feature_stats_for_inputs.get(feature_name, {}).get('user_label', feature_name)
                            st.error(f"Value for '{raw_label_part}' must be non-negative. Skipping {feature_name} for pillar scores.")
                            imaginary_country_normalized_features[feature_name] = np.nan
                            continue
                        value_to_normalize = np.log1p(user_typed_value)
                    else:
                        value_to_normalize = user_typed_value


                    norm_score = np.nan # Default if stats are missing for the feature
                    if feature_name in results_df.columns:
                        feat_series_global = pd.to_numeric(results_df[feature_name], errors='coerce').dropna()
                        if not feat_series_global.empty:
                            actual_min_global = feat_series_global.min()
                            actual_max_global = feat_series_global.max()

                            if properties.get('type') == 'optimal_range':
                                ideal_min = properties['ideal_min']
                                ideal_max = properties['ideal_max']
                                if ideal_min > ideal_max: ideal_min, ideal_max = ideal_max, ideal_min
                                
                                temp_score = 0.0 # Default for optimal range before conditions
                                if value_to_normalize >= ideal_min and value_to_normalize <= ideal_max:
                                    temp_score = 1.0
                                elif value_to_normalize < ideal_min:
                                    if ideal_min > actual_min_global and abs(ideal_min - actual_min_global) > 1e-9:
                                        temp_score = (value_to_normalize - actual_min_global) / (ideal_min - actual_min_global)
                                    else: temp_score = 0.0
                                elif value_to_normalize > ideal_max:
                                    if actual_max_global > ideal_max and abs(actual_max_global - ideal_max) > 1e-9:
                                        temp_score = 1.0 - (value_to_normalize - ideal_max) / (actual_max_global - ideal_max)
                                    else: temp_score = 0.0
                                norm_score = np.clip(temp_score, 0.0, 1.0)
                            else: # Standard Min-Max
                                if actual_max_global == actual_min_global:
                                    norm_score = 0.5 # Or 1.0 if higher_is_better else 0.0 - 0.5 is neutral
                                else:
                                    norm_score = (value_to_normalize - actual_min_global) / (actual_max_global - actual_min_global)
                                if not properties.get('higher_is_better', True):
                                    norm_score = 1.0 - norm_score
                                norm_score = np.clip(norm_score, 0.0, 1.0)
                            imaginary_country_normalized_features[feature_name] = norm_score
                        else: # feat_series_global is empty
                            st.warning(f"Not enough data in results_df for feature '{feature_name}' to determine global min/max for normalization. Assigning NaN.")
                            imaginary_country_normalized_features[feature_name] = np.nan
                    else:
                        st.warning(f"Feature '{feature_name}' (expected by features_dict) not found in results_df columns. Cannot normalize for pillar score. Assigning NaN.")
                        imaginary_country_normalized_features[feature_name] = np.nan
                if not all_features_processed_for_pillars: break # Break outer loop if error
            
            if all_features_processed_for_pillars:
                imaginary_pillar_scores = {}
                cols_p_scores = st.columns(len(features_dict)) # Create columns for pillar score metrics

                for i, (pillar_name, features_in_pillar) in enumerate(features_dict.items()):
                    pillar_score_sum = 0
                    count_valid_features = 0
                    for feature_name_in_pillar in features_in_pillar.keys():
                        norm_val = imaginary_country_normalized_features.get(feature_name_in_pillar)
                        if pd.notna(norm_val):
                            pillar_score_sum += norm_val
                            count_valid_features += 1
                    
                    current_pillar_score = np.nan
                    if count_valid_features > 0:
                        current_pillar_score = pillar_score_sum / count_valid_features
                    imaginary_pillar_scores[pillar_name] = current_pillar_score

                    with cols_p_scores[i]:
                        # Use pillar_display_names if you have it, or generate from pillar_name
                        display_pillar_name = pillar_name.split(':')[-1].strip() if ':' in pillar_name else pillar_name
                        st.metric(
                            label=display_pillar_name, 
                            value=f"{current_pillar_score:.4f}" if pd.notna(current_pillar_score) else "N/A"
                        )
        if 'predicted_final_score' in locals() and pd.notna(predicted_final_score):
            st.subheader("How your location compares to real places:")
            better_than = (results_df['Final_Survivability_Score'] < predicted_final_score).sum()
            percentile = (better_than / len(results_df)) * 100
            st.write(f"Your imaginary location scores better than {better_than} real locations ({percentile:.1f}% percentile)")



