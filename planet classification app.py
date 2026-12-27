import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings('ignore')

# --- Page Configuration ---
st.set_page_config(
    page_title="Exoplanet Size Classifier & Forecast",
    page_icon="🪐",
    layout="wide"
)

st.title("🪐 Exoplanet Data Exploration, Classification & SARIMA Forecast")
st.markdown(
    "An interactive dashboard analyzing confirmed exoplanets from the "
    "[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/), classifying "
    "their size category with **Decision Tree** & **Random Forest**, and forecasting "
    "annual discovery trends using **SARIMA**."
)

# --- 1. Data Loading & Cleaning ---
@st.cache_data(show_spinner="Fetching live data from NASA Exoplanet Archive...")
def load_data():
    url = (
        "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
        "query=select+*+from+pscomppars&format=csv"
    )
    raw_data = pd.read_csv(url)

    useful_columns = [
        'pl_name', 'hostname', 'pl_rade', 'pl_radeerr1', 'pl_radeerr2',
        'pl_orbsmax', 'pl_orbsmaxerr1', 'pl_orbsmaxerr2', 'pl_orbper',
        'pl_orbeccen', 'pl_bmasse', 'pl_dens', 'pl_insol', 'pl_eqt',
        'st_teff', 'st_rad', 'st_mass', 'sy_snum', 'sy_pnum',
        'discoverymethod', 'disc_year'  # Added disc_year for SARIMA time series
    ]
    useful_columns = [col for col in useful_columns if col in raw_data.columns]

    df = raw_data[useful_columns].copy()
    df = df.ffill().bfill()

    # Create planet size categories
    size_categories = ['Earth-sized', 'Super-Earth', 'Neptune-sized', 'Jupiter-sized', 'Super-Jupiter']
    df['size_category'] = pd.cut(
        df['pl_rade'],
        bins=[-float('inf'), 1.25, 2.0, 6.0, 15.0, float('inf')],
        labels=size_categories
    )
    return df

data = load_data()

# --- Sidebar Navigation & Filters ---
st.sidebar.header("Navigation & Filters")
page = st.sidebar.radio(
    "Go to:",
    ["Data Exploration", "Visualizations", "Classification Models (DT & RF)", "SARIMA Forecast"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Global Dataset Filters")
methods = st.sidebar.multiselect(
    "Discovery Method",
    options=sorted(data['discoverymethod'].unique()),
    default=sorted(data['discoverymethod'].unique())
)
filtered_data = data[data['discoverymethod'].isin(methods)]

# --- Page 1: Data Exploration ---
if page == "Data Exploration":
    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Planets", f"{filtered_data.shape[0]:,}")
    col2.metric("Total Columns", f"{filtered_data.shape[1]}")
    col3.metric("Unique Host Stars", f"{filtered_data['hostname'].nunique():,}")

    st.subheader("Raw Dataset Preview")
    st.dataframe(filtered_data.head(100), use_container_width=True)

    st.subheader("Planet Size Categories Breakdown")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        cat_counts = filtered_data['size_category'].value_counts()
        st.dataframe(cat_counts.rename("Count"), use_container_width=True)
    with col_b:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(cat_counts.index.astype(str), cat_counts.values, color='#4C72B0', edgecolor='black')
        ax.set_xlabel('Planet size category')
        ax.set_ylabel('Count')
        ax.set_title('Planet Size Categories')
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

    st.subheader("DataFrame Info / Column Types")
    info_df = pd.DataFrame({
        "Column": filtered_data.columns,
        "Non-Null Count": filtered_data.notna().sum().values,
        "Dtype": filtered_data.dtypes.astype(str).values
    })
    st.dataframe(info_df, use_container_width=True, hide_index=True)

# --- Page 2: Visualizations ---
elif page == "Visualizations":
    st.header("Exploratory Visualizations")

    st.subheader("Planet Radius vs. Host Star Radius")
    corr = filtered_data['pl_rade'].corr(filtered_data['st_rad'])
    st.write(f"**Pearson Correlation (`pl_rade` vs `st_rad`):** `{corr:.4f}`")

    fig1, ax1 = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        y=filtered_data['pl_rade'],
        x=filtered_data['st_rad'],
        hue=filtered_data['size_category'],
        alpha=0.7,
        ax=ax1
    )
    ax1.set_xlabel("Host Star Radius (Solar Radii)")
    ax1.set_ylabel("Planet Radius (Earth Radii)")
    ax1.set_title("Planet Radius vs. Star Radius")
    st.pyplot(fig1)

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribution of Planet Radii")
        r_xlim = st.slider("Max Radius (Earth radii)", 5, 50, 25)
        fig2, ax2 = plt.subplots()
        ax2.hist(filtered_data['pl_rade'], bins=500, edgecolor='black', color='#55A868')
        ax2.set_title('Distribution of Planet Radii')
        ax2.legend(['Planet Radii'])
        ax2.set_xlabel('Planet Radius (Earth radii)')
        ax2.set_ylabel('Count')
        ax2.set_xlim(0, r_xlim)
        st.pyplot(fig2)

    with col2:
        st.subheader("Distribution of Planet Masses")
        m_xlim = st.slider("Max Mass (Earth masses)", 50, 2000, 500)
        fig3, ax3 = plt.subplots()
        ax3.hist(filtered_data['pl_bmasse'], bins=100, edgecolor='black', color='#C44E52')
        ax3.set_title('Distribution of Planet Masses')
        ax3.legend(['Planet Masses'])
        ax3.set_xlabel('Planet Mass (Earth masses)')
        ax3.set_ylabel('Count')
        ax3.set_xlim(0, m_xlim)
        st.pyplot(fig3)

# --- Page 3: Decision Tree & Random Forest ---
elif page == "Classification Models (DT & RF)":
    st.header("Decision Tree vs. Random Forest Classifier")

    features = [
        'pl_bmasse', 'pl_orbper', 'pl_orbeccen',
        'pl_insol', 'st_teff', 'st_mass', 'st_rad'
    ]

    # Sidebar controls for hyperparameters
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Selection & Hyperparameters")
    model_choice = st.sidebar.selectbox("Select Model to Inspect", ["Random Forest", "Decision Tree"])
    test_size = st.sidebar.slider("Test Set Size", 0.1, 0.4, 0.2, 0.05)

    max_depth = st.sidebar.slider("Max Depth", 1, 100, 20)
    min_samples_split = st.sidebar.slider("Min Samples Split", 2, 50, 10)
    min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 20, 5)
    n_estimators = st.sidebar.slider("RF: Number of Trees", 50, 500, 100, 50)

    # Clean & split
    X = data[features]
    y = data['size_category']
    groups = data['hostname']

    valid = y.notna()
    X_clean = X.loc[valid].copy()
    y_clean = y.loc[valid].copy()
    groups = groups.loc[valid].copy()

    imputer = SimpleImputer(strategy='median')
    X_clean = pd.DataFrame(
        imputer.fit_transform(X_clean),
        index=X_clean.index,
        columns=X_clean.columns
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y_clean,
        test_size=test_size,
        stratify=y_clean,
        random_state=42
    )

    # Train both models for comparison
    dt_model = Pipeline([
        ('model', DecisionTreeClassifier(
            criterion='gini',
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            class_weight='balanced',
            random_state=42
        ))
    ])
    rf_model = Pipeline([
        ('model', RandomForestClassifier(
            n_estimators=n_estimators,
            criterion='gini',
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ))
    ])

    dt_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    y_pred_dt = dt_model.predict(X_test)
    y_pred_rf = rf_model.predict(X_test)

    acc_dt = accuracy_score(y_test, y_pred_dt)
    acc_rf = accuracy_score(y_test, y_pred_rf)

    active_model = rf_model if model_choice == "Random Forest" else dt_model
    active_preds = y_pred_rf if model_choice == "Random Forest" else y_pred_dt

    # Top Metrics Comparison
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Random Forest Accuracy", f"{acc_rf:.2%}", delta=f"{(acc_rf - acc_dt):.2%} vs DT")
    m2.metric("Decision Tree Accuracy", f"{acc_dt:.2%}")
    m3.metric("Train / Test Rows", f"{X_train.shape[0]} / {X_test.shape[0]}")
    m4.metric("Unique Host Stars", f"{groups.nunique():,}")

    # Classification Report
    st.subheader(f"Classification Report ({model_choice})")
    report_dict = classification_report(y_test, active_preds, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

    # Feature Importance Chart
    st.subheader(f"Feature Importance ({model_choice})")
    importances = active_model.named_steps['model'].feature_importances_
    fi_df = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values("Importance", ascending=True)
    fig_fi, ax_fi = plt.subplots(figsize=(8, 4))
    ax_fi.barh(fi_df["Feature"], fi_df["Importance"], color="#4C72B0", edgecolor="black")
    ax_fi.set_xlabel("Importance Score")
    ax_fi.set_title(f"{model_choice} Feature Importances")
    st.pyplot(fig_fi)

    # Sample Predictions
    st.subheader(f"First 20 Test Predictions vs. Actual ({model_choice})")
    pred_comparison = pd.DataFrame({
        "Actual": y_test.values[:20],
        "Predicted": active_preds[:20],
        "Match": y_test.values[:20] == active_preds[:20]
    })
    st.dataframe(pred_comparison, use_container_width=True)

    # Interactive Prediction Form
    st.markdown("---")
    st.subheader("🔮 Predict a Custom Exoplanet's Size (Compare Both Models)")
    with st.form("prediction_form"):
        c1, c2, c3, c4 = st.columns(4)
        pl_bmasse = c1.number_input("Planet Mass (Earth masses)", value=1.0, min_value=0.0)
        pl_orbper = c2.number_input("Orbital Period (days)", value=365.25, min_value=0.0)
        pl_orbeccen = c3.number_input("Eccentricity", value=0.017, min_value=0.0, max_value=1.0)
        pl_insol = c4.number_input("Insolation Flux (Earth flux)", value=1.0, min_value=0.0)

        c5, c6, c7 = st.columns(3)
        st_teff = c5.number_input("Star Temp (K)", value=5778.0, min_value=0.0)
        st_mass = c6.number_input("Star Mass (Solar masses)", value=1.0, min_value=0.0)
        st_rad = c7.number_input("Star Radius (Solar radii)", value=1.0, min_value=0.0)

        submitted = st.form_submit_button("Predict Size Category")
        if submitted:
            input_df = pd.DataFrame([{
                'pl_bmasse': pl_bmasse, 'pl_orbper': pl_orbper,
                'pl_orbeccen': pl_orbeccen, 'pl_insol': pl_insol,
                'st_teff': st_teff, 'st_mass': st_mass, 'st_rad': st_rad
            }])
            p_dt = dt_model.predict(input_df)[0]
            p_rf = rf_model.predict(input_df)[0]
            res1, res2 = st.columns(2)
            res1.success(f"**Random Forest Prediction:** {p_rf}")
            res2.info(f"**Decision Tree Prediction:** {p_dt}")

    if model_choice == "Decision Tree":
        st.markdown("---")
        st.subheader("Decision Tree Structure (Top Levels)")
        plot_depth = st.slider("Display Depth", 1, 5, 3)
        fig_tree, ax_tree = plt.subplots(figsize=(18, 8))
        plot_tree(
            dt_model.named_steps['model'],
            feature_names=features,
            class_names=dt_model.named_steps['model'].classes_.astype(str),
            filled=True,
            max_depth=plot_depth,
            fontsize=9,
            ax=ax_tree
        )
        st.pyplot(fig_tree)

# --- Page 4: SARIMA Time-Series Forecast ---
elif page == "SARIMA Forecast":
    st.header("SARIMA Time-Series Forecast: Annual Exoplanet Discoveries")

    if 'disc_year' not in filtered_data.columns:
        st.error("The `disc_year` column is missing from the dataset.")
    else:
        # Aggregate planet discoveries per year
        ts = (
            filtered_data['disc_year']
            .dropna()
            .astype(int)
            .value_counts()
            .sort_index()
        )
        # Reindex to fill any missing years with 0
        full_years = range(ts.index.min(), ts.index.max() + 1)
        ts = ts.reindex(full_years, fill_value=0)
        ts.index = pd.to_datetime(ts.index, format='%Y')

        st.sidebar.markdown("---")
        st.sidebar.subheader("SARIMA Parameters")
        forecast_steps = st.sidebar.slider("Years to Forecast", 1, 15, 5)

        col_p, col_d, col_q = st.sidebar.columns(3)
        p = col_p.number_input("p", 0, 5, 1)
        d = col_d.number_input("d", 0, 2, 1)
        q = col_q.number_input("q", 0, 5, 1)

        col_P, col_D, col_Q, col_s = st.sidebar.columns(4)
        P = col_P.number_input("P", 0, 3, 1)
        D = col_D.number_input("D", 0, 2, 0)
        Q = col_Q.number_input("Q", 0, 3, 1)
        s = col_s.number_input("s", 1, 12, 4)

        try:
            with st.spinner("Fitting SARIMA model..."):
                sarima_model = SARIMAX(
                    ts,
                    order=(p, d, q),
                    seasonal_order=(P, D, Q, s),
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
                results = sarima_model.fit(disp=False)
                forecast_obj = results.get_forecast(steps=forecast_steps)
                forecast_mean = forecast_obj.predicted_mean.clip(lower=0)
                conf_int = forecast_obj.conf_int().clip(lower=0)

            # Plot
            fig_s, ax_s = plt.subplots(figsize=(10, 5))
            ax_s.plot(ts.index.year, ts.values, label="Observed Discoveries", marker='o', color='#4C72B0')
            ax_s.plot(
                forecast_mean.index.year,
                forecast_mean.values,
                label="SARIMA Forecast",
                marker='o',
                color='#C44E52',
                linestyle='--'
            )
            ax_s.fill_between(
                conf_int.index.year,
                conf_int.iloc[:, 0],
                conf_int.iloc[:, 1],
                color='#C44E52',
                alpha=0.2,
                label="95% Confidence Interval"
            )
            ax_s.set_title(f"Annual Exoplanet Discoveries — SARIMA({p},{d},{q})x({P},{D},{Q},{s})")
            ax_s.set_xlabel("Year")
            ax_s.set_ylabel("Number of Planets Discovered")
            ax_s.legend()
            ax_s.grid(True, alpha=0.3)
            st.pyplot(fig_s)

            # Forecast table
            st.subheader("Forecasted Values")
            fc_df = pd.DataFrame({
                "Year": forecast_mean.index.year,
                "Predicted Discoveries": forecast_mean.round(1).values,
                "Lower 95% CI": conf_int.iloc[:, 0].round(1).values,
                "Upper 95% CI": conf_int.iloc[:, 1].round(1).values
            })
            st.dataframe(fc_df, use_container_width=True, hide_index=True)

            with st.expander("View SARIMA Model Summary"):
                st.text(results.summary())

        except Exception as e:
            st.error(f"Could not fit SARIMA model with the selected parameters: {e}")