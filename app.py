import streamlit as st
import pandas as pd
import plotly.express as px
from google import genai
from dotenv import load_dotenv
import os

# -------------------------
# CONFIG
# -------------------------

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

st.set_page_config(
    page_title="AI Data Dashboard",
    layout="wide"
)

# -------------------------
# LOAD DATA
# -------------------------

@st.cache_data
def load_data(file):

    # Try semicolon first, fall back to comma
    df = pd.read_csv(file, sep=";", low_memory=False)

    if len(df.columns) == 1:
        file.seek(0)
        df = pd.read_csv(file, low_memory=False)

    return df


# -------------------------
# CLEAN DATA
# -------------------------

def clean_data(df):

    # Clean column names
    df.columns = df.columns.str.strip()

    # Remove empty rows + duplicates
    df.dropna(how="all", inplace=True)
    df.drop_duplicates(inplace=True)

    # Smart numeric conversion
    for col in df.columns:

        if df[col].dtype == "object":

            cleaned = (
                df[col]
                .astype(str)
                .str.strip()
                .str.replace(" ", "", regex=False)
                .str.replace(",", ".", regex=False)
                .str.replace("€", "", regex=False)
            )

            converted = pd.to_numeric(
                cleaned,
                errors="coerce"
            )

            # Convert only if mostly numeric
            if converted.notna().sum() > len(df) * 0.5:
                df[col] = converted

    return df


# -------------------------
# GENERATE AI INSIGHTS
# -------------------------

def generate_insights(df):

    summary = df.describe().to_string()

    # Use a representative sample for the prompt only —
    # full stats still come from the complete dataset
    sample = df.sample(min(10, len(df)), random_state=42).to_string()

    prompt = f"""
    You are a senior data analyst.

    Analyze this dataset and provide:

    - key trends
    - anomalies
    - correlations
    - important observations
    - business or healthcare insights
    - recommendations

    Dataset Summary:
    {summary}

    Sample Data:
    {sample}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return (
        response.text
        if response.text
        else "No insights generated."
    )


# -------------------------
# CREATE CHART
# -------------------------

def create_chart(df, x, y, chart_type):

    # For very large datasets aggregate before plotting
    # to avoid sending millions of points to the browser
    if len(df) > 100_000:
        chart_df = (
            df.groupby(x, as_index=False)[y]
            .mean()
            .sort_values(y, ascending=False)
            .head(100)
        )
        title_suffix = " (aggregated mean, top 100)"
    else:
        chart_df = df
        title_suffix = ""

    title = f"{y} by {x}{title_suffix}"

    if chart_type == "Bar":
        return px.bar(chart_df, x=x, y=y, title=title)

    elif chart_type == "Line":
        return px.line(chart_df, x=x, y=y, title=title)

    # Scatter: cap at 50k points to keep the browser responsive
    return px.scatter(
        chart_df.head(50_000),
        x=x,
        y=y,
        title=title
    )


# -------------------------
# UI
# -------------------------

st.title("🤖 AI Data Insights Dashboard")

st.write(
    "Upload a CSV file to generate charts and AI insights."
)

uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)

# -------------------------
# MAIN APP
# -------------------------

if uploaded_file:

    try:

        # Load + preprocess (no row cap)
        df = load_data(uploaded_file)
        df = clean_data(df)

        # Success message
        st.success(
            f"{df.shape[0]:,} rows | {df.shape[1]} columns loaded"
        )

        # Preview
        st.subheader("📄 Dataset Preview")
        st.dataframe(df.head())

        # Detect columns
        numeric_cols = df.select_dtypes(
            include="number"
        ).columns.tolist()

        text_cols = df.select_dtypes(
            exclude="number"
        ).columns.tolist()

        # -------------------------
        # CHARTS
        # -------------------------

        st.subheader("📊 Charts")

        if numeric_cols and text_cols:

            # Disable scatter for huge datasets
            chart_options = (
                ["Bar", "Line"]
                if len(df) > 100_000
                else ["Bar", "Line", "Scatter"]
            )

            c1, c2, c3 = st.columns(3)

            with c1:
                x_col = st.selectbox("Category", text_cols)

            with c2:
                y_col = st.selectbox("Numeric", numeric_cols)

            with c3:
                chart_type = st.selectbox("Chart", chart_options)

            fig = create_chart(df, x_col, y_col, chart_type)

            st.plotly_chart(fig, width="stretch")

        else:

            st.warning("No valid numeric columns detected.")

        # -------------------------
        # AI INSIGHTS
        # -------------------------

        st.subheader("🤖 AI Insights")

        if st.button("Generate Insights"):

            with st.spinner("Generating insights..."):

                insights = generate_insights(df)

                st.success("Insights generated successfully!")

                st.write(insights)

    except Exception as e:

        st.error(f"Error: {e}")