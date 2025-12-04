# 🌍 Apocalypse Survivability Predictor

A comprehensive data science project analyzing global regions to determine the best places to survive in an apocalyptic scenario, based on environmental stability, hazard exposure, resource availability, and societal factors.


## 📖 Project Overview

This project addresses the question: **"What is the best place to survive the apocalypse?"**

We define the "apocalypse" as a future characterized by:
- Increased environmental instability
- More frequent natural disasters
- Climate pressures affecting resources
- Fracturing of global/national systems
- Heightened local risks and resource scarcities
- Potential for societal disruption

## 🎯 Methodology

The project evaluates regions at the **state/province level** across four key pillars:

### Pillar 1: Environmental Stability
- Average temperature (optimal range: 18-26°C)
- Elevation (optimal range: 50-1000m)
- Rainy days percentage
- Humidity levels

### Pillar 2: Hazard Exposure
- Distance to dangerous volcanoes
- Distance to nuclear plants
- Earthquake frequency
- Tsunami events
- Flood severity
- Ecological threat index

### Pillar 3: Resource Availability & Infrastructure
- Arable land percentage
- Agricultural land percentage
- Clean water access

### Pillar 4: Societal Stability & Health Systems
- Healthcare infrastructure
- Political stability
- Social cohesion indicators

## 🚀 Features

- **Interactive Streamlit Dashboard**: Explore survivability scores and metrics for global regions
- **Machine Learning Model**: XGBoost-based predictor trained on multi-source data
- **Geospatial Visualization**: Interactive maps showing survivability rankings
- **Comprehensive Data Pipeline**: Web scraping, API integration, and data fusion from multiple sources

## 📊 Data Sources

The project integrates data from:
- Natural Earth database (geographical data)
- World Development Indicators
- Aquastat (water resources)
- Natural disaster databases (earthquakes, tsunamis, volcanoes)
- Climate and weather APIs
- Nuclear facility databases

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/BidoElguindy/Apocalypse_project.git
cd Apocalypse_project
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 💻 Usage

### Running the Streamlit App

Launch the interactive dashboard:
```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

### Running the Jupyter Notebook

For detailed analysis and model training:
```bash
jupyter notebook full_project.ipynb
```

## 📁 Project Structure

```
Apocalypse_project/
│
├── app.py                              # Streamlit web application
├── full_project.ipynb                  # Main analysis notebook
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore rules
│
├── survivability_results.csv           # Final survivability scores
├── df_states.csv                       # Processed state-level data
│
├── survivability_predictor_model.joblib    # Trained ML model
├── model_feature_names.joblib              # Feature names for model
├── model_feature_scaler.joblib             # Feature scaling parameters
│
└── Usefull_data/                       # Raw and processed datasets
    ├── cleaned_dataset.csv
    ├── final_states.csv
    ├── earthquakes.tsv
    ├── tsunamis.tsv
    ├── volcano-events.tsv
    ├── aquastats.csv
    ├── worldcities.csv
    └── ne_10m_admin_1_states_provinces/    # Shapefile data
```

## 🔬 Technical Highlights

- **Data Collection**: Web scraping with BeautifulSoup, Selenium, and API integration
- **Data Processing**: GeoPandas for geospatial operations, fuzzy matching for location normalization
- **Feature Engineering**: Log transformations, optimal range calculations, PCA dimensionality reduction
- **Machine Learning**: XGBoost regression with feature importance analysis
- **Visualization**: Interactive Plotly charts, Folium maps, and statistical plots

## 📈 Model Performance

The XGBoost model predicts survivability scores based on the engineered features from all four pillars, with performance metrics available in the notebook.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is created for educational purposes as part of a data science course.

---

**Note**: This project is a data science exploration and should not be used as the sole basis for real-world decision-making regarding disaster preparedness or relocation.
