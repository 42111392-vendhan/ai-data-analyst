import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from dotenv import load_dotenv
from google import genai


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# GEMINI SETUP
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if GEMINI_API_KEY:
    client = genai.Client(api_key=GEMINI_API_KEY)
else:
    client = None


# ============================================================
# SESSION STATE
# ============================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "last_entity" not in st.session_state:
    st.session_state.last_entity = None


# ============================================================
# TITLE
# ============================================================

st.title("🤖 AI Data Analyst")

st.write(
    "Upload your dataset, filter it, explore it, "
    "ask follow-up questions and generate AI insights."
)


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "📁 Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is None:

    st.info("👆 Upload a CSV or Excel file to begin.")
    st.stop()


# ============================================================
# READ FILE
# ============================================================

try:

    if uploaded_file.name.lower().endswith(".csv"):

        df = pd.read_csv(uploaded_file)

    else:

        df = pd.read_excel(uploaded_file)

except Exception as e:

    st.error(f"❌ Could not read the file: {e}")
    st.stop()


if df.empty:

    st.warning("The uploaded dataset is empty.")
    st.stop()


# ============================================================
# DATE DETECTION
# ============================================================

date_column = None

for column in df.columns:

    if "date" in column.lower():

        try:

            df[column] = pd.to_datetime(
                df[column],
                errors="coerce"
            )

            date_column = column
            break

        except Exception:
            pass


# ============================================================
# COLUMN DETECTION
# ============================================================

def find_column(words):

    for column in df.columns:

        cleaned = (
            column.lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        for word in words:

            if word in cleaned:
                return column

    return None


quantity_column = find_column(
    ["quantity", "qty", "units"]
)

price_column = find_column(
    ["unit_price", "price"]
)

region_column = find_column(
    ["region", "location"]
)

product_column = find_column(
    ["product", "item"]
)

category_column = find_column(
    ["category"]
)


# ============================================================
# SIDEBAR FILTERS
# ============================================================

st.sidebar.header("🎛️ Interactive Filters")

filtered_df = df.copy()


# REGION FILTER

if region_column:

    region_options = (
        ["All"]
        + sorted(
            df[region_column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
    )

    selected_region = st.sidebar.selectbox(
        "Region",
        region_options
    )

    if selected_region != "All":

        filtered_df = filtered_df[
            filtered_df[region_column].astype(str)
            == selected_region
        ]


# PRODUCT FILTER

if product_column:

    product_options = (
        ["All"]
        + sorted(
            df[product_column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
    )

    selected_product = st.sidebar.selectbox(
        "Product",
        product_options
    )

    if selected_product != "All":

        filtered_df = filtered_df[
            filtered_df[product_column].astype(str)
            == selected_product
        ]


# CATEGORY FILTER

if category_column:

    category_options = (
        ["All"]
        + sorted(
            df[category_column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
    )

    selected_category = st.sidebar.selectbox(
        "Category",
        category_options
    )

    if selected_category != "All":

        filtered_df = filtered_df[
            filtered_df[category_column].astype(str)
            == selected_category
        ]


# DATE FILTER

if date_column:

    valid_dates = df[date_column].dropna()

    if not valid_dates.empty:

        min_date = valid_dates.min().date()
        max_date = valid_dates.max().date()

        selected_dates = st.sidebar.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )

        if (
            isinstance(selected_dates, (list, tuple))
            and len(selected_dates) == 2
        ):

            start_date = pd.to_datetime(
                selected_dates[0]
            )

            end_date = pd.to_datetime(
                selected_dates[1]
            )

            filtered_df = filtered_df[
                (filtered_df[date_column] >= start_date)
                &
                (filtered_df[date_column] <= end_date)
            ]


# ============================================================
# CLEAR CHAT BUTTON
# ============================================================

if st.sidebar.button("🧹 Clear Chat"):

    st.session_state.chat_history = []
    st.session_state.last_entity = None

    st.rerun()


# ============================================================
# EMPTY FILTER RESULT
# ============================================================

if filtered_df.empty:

    st.warning(
        "⚠️ No rows match your selected filters."
    )

    st.stop()


# ============================================================
# DATASET PREVIEW
# ============================================================

st.header("📋 Dataset Preview")

st.dataframe(
    filtered_df,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# DATASET INFORMATION
# ============================================================

st.header("📊 Dataset Information")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Rows",
        filtered_df.shape[0]
    )

with col2:

    st.metric(
        "Columns",
        filtered_df.shape[1]
    )

with col3:

    st.metric(
        "Duplicate Rows",
        int(filtered_df.duplicated().sum())
    )


# ============================================================
# DATA QUALITY
# ============================================================

st.header("🔍 Data Quality")

quality_data = []

for column in filtered_df.columns:

    quality_data.append({

        "Column":
            column,

        "Data Type":
            str(filtered_df[column].dtype),

        "Missing Values":
            int(
                filtered_df[column]
                .isnull()
                .sum()
            ),

        "Unique Values":
            int(
                filtered_df[column]
                .nunique()
            )
    })


quality_df = pd.DataFrame(
    quality_data
)

st.dataframe(
    quality_df,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# NUMERICAL STATISTICS
# ============================================================

numeric_columns = (
    filtered_df
    .select_dtypes(
        include="number"
    )
    .columns
)

if len(numeric_columns) > 0:

    st.header("📈 Numerical Statistics")

    statistics = []

    for column in numeric_columns:

        statistics.append({

            "Column":
                column,

            "Count":
                int(
                    filtered_df[column]
                    .count()
                ),

            "Mean":
                round(
                    filtered_df[column]
                    .mean(),
                    2
                ),

            "Minimum":
                filtered_df[column]
                .min(),

            "Median":
                filtered_df[column]
                .median(),

            "Maximum":
                filtered_df[column]
                .max()
        })


    statistics_df = pd.DataFrame(
        statistics
    )

    st.dataframe(
        statistics_df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# SUMMARY VARIABLES
# ============================================================

total_quantity = None
average_price = None

best_region = None
best_region_quantity = None

best_product = None
best_product_quantity = None


if (
    quantity_column
    and pd.api.types.is_numeric_dtype(
        filtered_df[quantity_column]
    )
):

    total_quantity = int(
        filtered_df[quantity_column]
        .sum()
    )


if (
    price_column
    and pd.api.types.is_numeric_dtype(
        filtered_df[price_column]
    )
):

    average_price = float(
        filtered_df[price_column]
        .mean()
    )


if (
    region_column
    and quantity_column
):

    region_totals = (
        filtered_df
        .groupby(region_column)[quantity_column]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    if not region_totals.empty:

        best_region = region_totals.idxmax()

        best_region_quantity = int(
            region_totals.max()
        )


if (
    product_column
    and quantity_column
):

    product_totals = (
        filtered_df
        .groupby(product_column)[quantity_column]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    if not product_totals.empty:

        best_product = product_totals.idxmax()

        best_product_quantity = int(
            product_totals.max()
        )


# ============================================================
# BASIC SUMMARY
# ============================================================

st.header("📌 Basic Data Summary")

summary_columns = st.columns(3)


with summary_columns[0]:

    if total_quantity is not None:

        st.metric(
            "📦 Total Quantity",
            f"{total_quantity} units"
        )

    else:

        st.metric(
            "📦 Total Quantity",
            "N/A"
        )


with summary_columns[1]:

    if average_price is not None:

        st.metric(
            "💰 Average Price",
            f"₹{average_price:,.0f}"
        )

    else:

        st.metric(
            "💰 Average Price",
            "N/A"
        )


with summary_columns[2]:

    if best_region is not None:

        st.metric(
            "🏆 Top Region",
            best_region
        )

    else:

        st.metric(
            "🏆 Top Region",
            "N/A"
        )


# ============================================================
# KEY FINDINGS
# ============================================================

st.header("💡 Key Findings")


if best_region:

    st.write(
        f"🏆 **{best_region}** has the highest "
        f"total quantity with "
        f"**{best_region_quantity} units**."
    )


if best_product:

    st.write(
        f"📦 **{best_product}** has the highest "
        f"product quantity with "
        f"**{best_product_quantity} units**."
    )


if average_price is not None:

    st.write(
        f"💰 The average price is "
        f"**₹{average_price:,.0f}**."
    )


# ============================================================
# VISUAL ANALYSIS
# ============================================================

st.header("📊 Visual Analysis")


if len(numeric_columns) > 0:

    selected_numeric = st.selectbox(
        "Select numerical column",
        numeric_columns
    )

    fig, ax = plt.subplots()

    ax.hist(
        filtered_df[
            selected_numeric
        ].dropna(),
        bins=10
    )

    ax.set_title(
        f"Distribution of {selected_numeric}"
    )

    ax.set_xlabel(
        selected_numeric
    )

    ax.set_ylabel(
        "Frequency"
    )

    st.pyplot(fig)


if (
    region_column
    and quantity_column
):

    st.subheader(
        "📍 Quantity by Region"
    )

    st.bar_chart(
        region_totals
    )


if (
    product_column
    and quantity_column
):

    st.subheader(
        "📦 Quantity by Product"
    )

    st.bar_chart(
        product_totals
    )

# ============================================================
# DATA CLEANING ASSISTANT
# ============================================================

st.header("🧹 Data Cleaning Assistant")

st.write(
    "Detect common data-quality problems and create "
    "a cleaned version of the currently filtered dataset."
)

# ------------------------------------------------------------
# DETECT PROBLEMS
# ------------------------------------------------------------

duplicate_count = int(
    filtered_df.duplicated().sum()
)

missing_count = int(
    filtered_df.isnull().sum().sum()
)

empty_rows = int(
    filtered_df.isnull().all(axis=1).sum()
)

clean_col1, clean_col2, clean_col3 = st.columns(3)

with clean_col1:
    st.metric(
        "Duplicate Rows",
        duplicate_count
    )

with clean_col2:
    st.metric(
        "Missing Values",
        missing_count
    )

with clean_col3:
    st.metric(
        "Empty Rows",
        empty_rows
    )


# ------------------------------------------------------------
# MISSING VALUE DETAILS
# ------------------------------------------------------------

missing_table = (
    filtered_df
    .isnull()
    .sum()
    .reset_index()
)

missing_table.columns = [
    "Column",
    "Missing Values"
]

missing_table = missing_table[
    missing_table["Missing Values"] > 0
]


if not missing_table.empty:

    st.subheader("⚠️ Missing Value Details")

    st.dataframe(
        missing_table,
        width="stretch",
        hide_index=True
    )

else:

    st.success(
        "✅ No missing values detected."
    )


# ------------------------------------------------------------
# CLEANING OPTIONS
# ------------------------------------------------------------

st.subheader("⚙️ Cleaning Options")

remove_duplicates = st.checkbox(
    "Remove duplicate rows",
    value=True,
    key="clean_remove_duplicates"
)

remove_empty = st.checkbox(
    "Remove completely empty rows",
    value=True,
    key="clean_remove_empty"
)

fill_numeric = st.checkbox(
    "Fill missing numerical values with median",
    value=True,
    key="clean_fill_numeric"
)

fill_text = st.checkbox(
    "Fill missing text values with most common value",
    value=True,
    key="clean_fill_text"
)

strip_spaces = st.checkbox(
    "Remove extra spaces from text columns",
    value=True,
    key="clean_strip_spaces"
)


# ------------------------------------------------------------
# CLEAN DATA
# ------------------------------------------------------------

if st.button(
    "✨ Clean Dataset",
    key="clean_dataset_button"
):

    cleaned_df = filtered_df.copy()

    rows_before = cleaned_df.shape[0]

    missing_before = int(
        cleaned_df.isnull().sum().sum()
    )


    # Remove duplicates

    if remove_duplicates:

        cleaned_df = (
            cleaned_df
            .drop_duplicates()
        )


    # Remove empty rows

    if remove_empty:

        cleaned_df = (
            cleaned_df
            .dropna(
                how="all"
            )
        )


    # --------------------------------------------------------
    # NUMERIC MISSING VALUES
    # --------------------------------------------------------

    if fill_numeric:

        numeric_clean_columns = (
            cleaned_df
            .select_dtypes(
                include="number"
            )
            .columns
        )

        for column in numeric_clean_columns:

            if cleaned_df[column].isnull().any():

                median_value = (
                    cleaned_df[column]
                    .median()
                )

                cleaned_df[column] = (
                    cleaned_df[column]
                    .fillna(
                        median_value
                    )
                )


    # --------------------------------------------------------
    # TEXT MISSING VALUES
    # --------------------------------------------------------

    if fill_text:

        text_columns = (
            cleaned_df
            .select_dtypes(
                include=[
                    "object",
                    "string"
                ]
            )
            .columns
        )

        for column in text_columns:

            if cleaned_df[column].isnull().any():

                mode_values = (
                    cleaned_df[column]
                    .mode()
                )

                if not mode_values.empty:

                    cleaned_df[column] = (
                        cleaned_df[column]
                        .fillna(
                            mode_values.iloc[0]
                        )
                    )


    # --------------------------------------------------------
    # REMOVE EXTRA SPACES
    # --------------------------------------------------------

    if strip_spaces:

        text_columns = (
            cleaned_df
            .select_dtypes(
                include=[
                    "object",
                    "string"
                ]
            )
            .columns
        )

        for column in text_columns:

            cleaned_df[column] = (
                cleaned_df[column]
                .apply(
                    lambda value:
                    value.strip()
                    if isinstance(value, str)
                    else value
                )
            )


    # --------------------------------------------------------
    # AFTER CLEANING
    # --------------------------------------------------------

    rows_after = cleaned_df.shape[0]

    missing_after = int(
        cleaned_df
        .isnull()
        .sum()
        .sum()
    )

    st.success(
        "✅ Dataset cleaning completed."
    )

    result1, result2, result3 = st.columns(3)

    with result1:

        st.metric(
            "Rows Before",
            rows_before
        )

    with result2:

        st.metric(
            "Rows After",
            rows_after
        )

    with result3:

        st.metric(
            "Missing Values Left",
            missing_after
        )


    st.subheader("🧹 Cleaned Dataset Preview")

    st.dataframe(
        cleaned_df,
        width="stretch",
        hide_index=True
    )


    # --------------------------------------------------------
    # DOWNLOAD CLEANED DATA
    # --------------------------------------------------------

    cleaned_csv = (
        cleaned_df
        .to_csv(
            index=False
        )
        .encode("utf-8")
    )

    st.download_button(
        label="⬇️ Download Cleaned CSV",
        data=cleaned_csv,
        file_name="cleaned_dataset.csv",
        mime="text/csv",
        key="download_cleaned_dataset"
    )


    # --------------------------------------------------------
    # AI CLEANING EXPLANATION
    # --------------------------------------------------------

    if client:

        if st.button(
            "🤖 Explain Cleaning Results",
            key="explain_cleaning_button"
        ):

            cleaning_prompt = f"""
You are an AI Data Analyst.

Explain the following data-cleaning result
in simple professional language.

Rows before cleaning:
{rows_before}

Rows after cleaning:
{rows_after}

Missing values before cleaning:
{missing_before}

Missing values after cleaning:
{missing_after}

Duplicate rows originally detected:
{duplicate_count}

Cleaning actions selected:

Remove duplicates:
{remove_duplicates}

Remove empty rows:
{remove_empty}

Fill numerical missing values:
{fill_numeric}

Fill text missing values:
{fill_text}

Strip spaces:
{strip_spaces}

Explain:

1. What was cleaned.
2. Why these cleaning steps are useful.
3. Whether the dataset now looks ready for analysis.

Keep the answer concise.
"""

            try:

                with st.spinner(
                    "🤖 Reviewing cleaning results..."
                ):

                    response = (
                        client.models
                        .generate_content(
                            model="gemini-3.6-flash",
                            contents=cleaning_prompt
                        )
                    )

                st.markdown(
                    response.text
                )

            except Exception as e:

                st.error(
                    f"❌ AI explanation error: {e}"
                )

# ============================================================
# SMART CHART GENERATOR
# ============================================================

st.header("📊 Smart Chart Generator")

st.write(
    "Create custom visualizations from the currently filtered dataset."
)

categorical_columns = (
    filtered_df
    .select_dtypes(
        exclude="number"
    )
    .columns
    .tolist()
)

chart_numeric_columns = (
    filtered_df
    .select_dtypes(
        include="number"
    )
    .columns
    .tolist()
)


if (
    len(categorical_columns) > 0
    and len(chart_numeric_columns) > 0
):

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        x_column = st.selectbox(
            "X-axis",
            categorical_columns,
            key="chart_x"
        )

    with chart_col2:

        y_column = st.selectbox(
            "Y-axis",
            chart_numeric_columns,
            key="chart_y"
        )


    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:

        calculation = st.selectbox(
            "Calculation",
            [
                "Sum",
                "Average",
                "Count"
            ],key="smart_chart_calculation"
        )

    with chart_col4:

        chart_type = st.selectbox(
            "Chart Type",
            [
                "Bar Chart",
                "Line Chart",
                "Area Chart"
            ],key="smart_chart_type"
        )


    # ========================================================
    # CREATE CHART DATA
    # ========================================================

    if calculation == "Sum":

        chart_data = (
            filtered_df
            .groupby(x_column)[y_column]
            .sum()
            .sort_values(
                ascending=False
            )
        )


    elif calculation == "Average":

        chart_data = (
            filtered_df
            .groupby(x_column)[y_column]
            .mean()
            .sort_values(
                ascending=False
            )
        )


    else:

        chart_data = (
            filtered_df
            .groupby(x_column)[y_column]
            .count()
            .sort_values(
                ascending=False
            )
        )


    # ========================================================
    # DISPLAY CHART
    # ========================================================

    st.subheader(
        f"{calculation} of {y_column} by {x_column}"
    )


    if chart_type == "Bar Chart":

        st.bar_chart(
            chart_data
        )


    elif chart_type == "Line Chart":

        st.line_chart(
            chart_data
        )


    elif chart_type == "Area Chart":

        st.area_chart(
            chart_data
        )


    # ========================================================
    # CHART DATA TABLE
    # ========================================================

    with st.expander(
        "🔍 View Chart Data"
    ):

        chart_table = (
            chart_data
            .reset_index()
        )

        st.dataframe(
            chart_table,
            use_container_width=True,
            hide_index=True
        )

else:

    st.info(
        "This dataset needs at least one categorical "
        "and one numerical column to create charts."
    )
# ============================================================
# SMART CHART GENERATOR
# ============================================================

st.header("📊 Smart Chart Generator")

st.write(
    "Create custom charts from the currently filtered dataset."
)

categorical_columns = (
    filtered_df
    .select_dtypes(exclude="number")
    .columns
    .tolist()
)

chart_numeric_columns = (
    filtered_df
    .select_dtypes(include="number")
    .columns
    .tolist()
)

if categorical_columns and chart_numeric_columns:

    col1, col2 = st.columns(2)

    with col1:
        x_column = st.selectbox(
            "X-axis",
            categorical_columns,
            key="smart_chart_x"
        )

    with col2:
        y_column = st.selectbox(
            "Y-axis",
            chart_numeric_columns,
            key="smart_chart_y"
        )

    col3, col4 = st.columns(2)

    with col3:
        calculation = st.selectbox(
            "Calculation",
            ["Sum", "Average", "Count"]
        )

    with col4:
        chart_type = st.selectbox(
            "Chart Type",
            ["Bar Chart", "Line Chart", "Area Chart"]
        )

    # Build chart data
    if calculation == "Sum":

        chart_data = (
            filtered_df
            .groupby(x_column)[y_column]
            .sum()
            .sort_values(ascending=False)
        )

    elif calculation == "Average":

        chart_data = (
            filtered_df
            .groupby(x_column)[y_column]
            .mean()
            .sort_values(ascending=False)
        )

    else:

        chart_data = (
            filtered_df
            .groupby(x_column)[y_column]
            .count()
            .sort_values(ascending=False)
        )

    st.subheader(
        f"{calculation} of {y_column} by {x_column}"
    )

    if chart_type == "Bar Chart":

        st.bar_chart(
            chart_data,
            width="stretch"
        )

    elif chart_type == "Line Chart":

        st.line_chart(
            chart_data,
            width="stretch"
        )

    else:

        st.area_chart(
            chart_data,
            width="stretch"
        )

    with st.expander("🔍 View Chart Data"):

        chart_table = chart_data.reset_index()

        st.dataframe(
            chart_table,
            width="stretch",
            hide_index=True
        )

else:

    st.info(
        "The dataset needs at least one categorical "
        "column and one numerical column."
    )

# ============================================================
# AI NATURAL LANGUAGE CHART GENERATOR
# ============================================================

import json
from google.genai import types


st.header("✨ AI Chart Generator")

st.write(
    "Describe the chart you want in normal English."
)

ai_chart_question = st.text_input(
    "What chart would you like?",
    placeholder="Example: Show total quantity by region as a bar chart",
    key="ai_chart_prompt"
)


if st.button(
    "🤖 Generate AI Chart",
    key="generate_ai_chart_button"
):

    if not ai_chart_question:

        st.warning(
            "Please describe the chart you want."
        )

    elif client is None:

        st.warning(
            "⚠️ Gemini API is not configured."
        )

    else:

        available_columns = (
            filtered_df
            .columns
            .tolist()
        )

        numeric_columns_for_ai = (
            filtered_df
            .select_dtypes(
                include="number"
            )
            .columns
            .tolist()
        )


        chart_prompt = f"""
You are an AI chart planning assistant.

The user wants to create a chart from a Pandas dataframe.

AVAILABLE COLUMNS:
{available_columns}

NUMERICAL COLUMNS:
{numeric_columns_for_ai}

USER REQUEST:
{ai_chart_question}

Choose the correct:

x_column
y_column
aggregation
chart_type
title

Rules:

- x_column must exactly match one available column.
- y_column must exactly match one numerical column.
- aggregation must be one of:
  sum, mean, count, min, max
- chart_type must be one of:
  bar, line, area
- Do not invent column names.
- "total" means sum.
- "average" means mean.
- "number of" means count.
- Use a short clear chart title.
"""


        chart_schema = {
            "type": "object",

            "properties": {

                "x_column": {
                    "type": "string"
                },

                "y_column": {
                    "type": "string"
                },

                "aggregation": {
                    "type": "string",
                    "enum": [
                        "sum",
                        "mean",
                        "count",
                        "min",
                        "max"
                    ]
                },

                "chart_type": {
                    "type": "string",
                    "enum": [
                        "bar",
                        "line",
                        "area"
                    ]
                },

                "title": {
                    "type": "string"
                }
            },

            "required": [
                "x_column",
                "y_column",
                "aggregation",
                "chart_type",
                "title"
            ]
        }


        try:

            with st.spinner(
                "🤖 Understanding your chart request..."
            ):

                response = (
                    client.models
                    .generate_content(

                        model="gemini-3.6-flash",

                        contents=chart_prompt,

                        config=types.GenerateContentConfig(

                            response_mime_type="application/json",

                            response_schema=chart_schema
                        )
                    )
                )


            chart_plan = json.loads(
                response.text
            )


            x_column = chart_plan[
                "x_column"
            ]

            y_column = chart_plan[
                "y_column"
            ]

            aggregation = chart_plan[
                "aggregation"
            ]

            chart_type = chart_plan[
                "chart_type"
            ]

            chart_title = chart_plan[
                "title"
            ]


            # =================================================
            # VALIDATE AI RESPONSE
            # =================================================

            if x_column not in filtered_df.columns:

                st.error(
                    f"❌ AI selected an invalid X-axis: "
                    f"{x_column}"
                )

                st.stop()


            if y_column not in filtered_df.columns:

                st.error(
                    f"❌ AI selected an invalid Y-axis: "
                    f"{y_column}"
                )

                st.stop()


            if not pd.api.types.is_numeric_dtype(
                filtered_df[y_column]
            ):

                st.error(
                    f"❌ {y_column} is not numerical."
                )

                st.stop()


            # =================================================
            # PANDAS CALCULATION
            # =================================================

            if aggregation == "sum":

                ai_chart_data = (
                    filtered_df
                    .groupby(x_column)[y_column]
                    .sum()
                )


            elif aggregation == "mean":

                ai_chart_data = (
                    filtered_df
                    .groupby(x_column)[y_column]
                    .mean()
                )


            elif aggregation == "count":

                ai_chart_data = (
                    filtered_df
                    .groupby(x_column)[y_column]
                    .count()
                )


            elif aggregation == "min":

                ai_chart_data = (
                    filtered_df
                    .groupby(x_column)[y_column]
                    .min()
                )


            else:

                ai_chart_data = (
                    filtered_df
                    .groupby(x_column)[y_column]
                    .max()
                )


            ai_chart_data = (
                ai_chart_data
                .sort_values(
                    ascending=False
                )
            )


            # =================================================
            # SHOW AI PLAN
            # =================================================

            st.success(
                "✅ AI understood your chart request."
            )


            with st.expander(
                "🧠 View AI Chart Plan"
            ):

                st.write(
                    f"**X-axis:** {x_column}"
                )

                st.write(
                    f"**Y-axis:** {y_column}"
                )

                st.write(
                    f"**Calculation:** {aggregation}"
                )

                st.write(
                    f"**Chart:** {chart_type}"
                )


            # =================================================
            # DISPLAY CHART
            # =================================================

            st.subheader(
                f"📊 {chart_title}"
            )


            if chart_type == "bar":

                st.bar_chart(
                    ai_chart_data,
                    width="stretch"
                )


            elif chart_type == "line":

                st.line_chart(
                    ai_chart_data,
                    width="stretch"
                )


            else:

                st.area_chart(
                    ai_chart_data,
                    width="stretch"
                )


            # =================================================
            # SHOW CALCULATED DATA
            # =================================================

            with st.expander(
                "📋 View Calculated Data"
            ):

                st.dataframe(
                    ai_chart_data
                    .reset_index(),

                    width="stretch",

                    hide_index=True
                )


        except Exception as e:

            st.error(
                f"❌ AI Chart error: {e}"
            )

# ============================================================
# AI BUSINESS REPORT
# ============================================================

st.header("🧠 AI Business Report")

st.write(
    "Generate an AI-powered report from "
    "the currently filtered dataset."
)


if st.button("✨ Generate AI Report"):

    if client is None:

        st.warning(
            "⚠️ Gemini API is not configured."
        )

    else:

        dataset_text = (
            filtered_df
            .to_csv(
                index=False
            )
        )

        report_prompt = f"""
You are a professional AI Data Analyst.

Analyze ONLY the following dataset.

DATASET:
{dataset_text}

Create a concise report with:

## Executive Summary

## Key Findings

## Best Performing Areas

## Potential Issues

## Business Recommendations

Rules:

- Do not invent information.
- Use only the supplied dataset.
- Include numerical values.
- Give 3 practical recommendations.
"""


        try:

            with st.spinner(
                "🧠 Generating AI report..."
            ):

                response = (
                    client.models
                    .generate_content(
                        model="gemini-3.6-flash",
                        contents=report_prompt
                    )
                )

            st.success(
                "✅ AI Report Generated"
            )

            st.markdown(
                response.text
            )


        except Exception as e:

            st.error(
                f"❌ Report generation failed: {e}"
            )


# ============================================================
# HELPER - DETECT ENTITY
# ============================================================

def detect_entity(question_text):

    q = question_text.lower()

    possible_columns = [

        (region_column, "region"),

        (product_column, "product"),

        (category_column, "category")
    ]

    for column, entity_type in possible_columns:

        if not column:
            continue

        values = (
            filtered_df[column]
            .dropna()
            .astype(str)
            .unique()
        )

        for value in values:

            if value.lower() in q:

                return {
                    "type": entity_type,
                    "column": column,
                    "value": value
                }

    return None


# ============================================================
# HELPER - FILTER ENTITY
# ============================================================

def get_entity_dataframe(entity):

    if not entity:
        return filtered_df

    column = entity.get("column")
    value = entity.get("value")

    if (
        column
        and column in filtered_df.columns
    ):

        return filtered_df[
            filtered_df[column]
            .astype(str)
            == str(value)
        ]

    return filtered_df


# ============================================================
# CHAT
# ============================================================

st.header("💬 AI Data Chat")

st.caption(
    "Ask questions and continue with follow-up questions."
)


# DISPLAY OLD MESSAGES

for message in st.session_state.chat_history:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# NEW QUESTION

question = st.chat_input(
    "Ask something about your data..."
)


if question:

    st.session_state.chat_history.append({

        "role": "user",

        "content": question
    })


    with st.chat_message("user"):

        st.markdown(question)


    q = question.lower().strip()

    answer = None


    # ========================================================
    # EXPLICIT ENTITY
    # ========================================================

    explicit_entity = detect_entity(
        question
    )


    # ========================================================
    # HIGHEST REGION QUANTITY
    # ========================================================

    if (
        region_column
        and quantity_column
        and "region" in q
        and "quantity" in q
        and (
            "highest" in q
            or "maximum" in q
            or "most" in q
        )
    ):

        answer = (
            f"🏆 **{best_region}** has the highest "
            f"total quantity with "
            f"**{best_region_quantity} units**."
        )

        st.session_state.last_entity = {

            "type": "region",

            "column": region_column,

            "value": best_region
        }


    # ========================================================
    # HIGHEST PRODUCT QUANTITY
    # ========================================================

    elif (
        product_column
        and quantity_column
        and "product" in q
        and "quantity" in q
        and (
            "highest" in q
            or "maximum" in q
            or "most" in q
        )
    ):

        answer = (
            f"🏆 **{best_product}** has the highest "
            f"total quantity with "
            f"**{best_product_quantity} units**."
        )

        st.session_state.last_entity = {

            "type": "product",

            "column": product_column,

            "value": best_product
        }


    # ========================================================
    # AVERAGE PRICE
    # ========================================================

    elif (
        price_column
        and "average" in q
        and "price" in q
    ):

        target_entity = explicit_entity


        if (
            target_entity is None
            and (
                "its" in q
                or "it" in q
                or "that" in q
            )
        ):

            target_entity = (
                st.session_state
                .last_entity
            )


        target_df = get_entity_dataframe(
            target_entity
        )


        if not target_df.empty:

            value = target_df[
                price_column
            ].mean()


            if target_entity:

                entity_name = (
                    target_entity[
                        "value"
                    ]
                )

                answer = (
                    f"💰 **{entity_name}** has an "
                    f"average price of "
                    f"**₹{value:,.0f}**."
                )

            else:

                answer = (
                    f"💰 The average price is "
                    f"**₹{value:,.0f}**."
                )


    # ========================================================
    # TOTAL QUANTITY
    # ========================================================

    elif (
        quantity_column
        and "total" in q
        and "quantity" in q
    ):

        target_entity = explicit_entity


        if (
            target_entity is None
            and (
                "its" in q
                or "it" in q
                or "that" in q
            )
        ):

            target_entity = (
                st.session_state
                .last_entity
            )


        target_df = get_entity_dataframe(
            target_entity
        )

        value = int(
            target_df[
                quantity_column
            ].sum()
        )


        if target_entity:

            entity_name = (
                target_entity["value"]
            )

            answer = (
                f"📦 **{entity_name}** has a total "
                f"quantity of **{value} units**."
            )

        else:

            answer = (
                f"📦 The total quantity is "
                f"**{value} units**."
            )


    # ========================================================
    # GEMINI FALLBACK
    # ========================================================

    if answer is None:

        if client:

            dataset_text = (
                filtered_df
                .to_csv(
                    index=False
                )
            )


            recent_history = (
                st.session_state
                .chat_history[-6:]
            )


            history_text = ""

            for item in recent_history:

                history_text += (
                    f"{item['role']}: "
                    f"{item['content']}\n"
                )


            last_entity = (
                st.session_state
                .last_entity
            )


            prompt = f"""
You are an AI Data Analyst.

Use ONLY the supplied dataset.

DATASET:
{dataset_text}

RECENT CHAT:
{history_text}

LAST REFERENCED ENTITY:
{last_entity}

CURRENT USER QUESTION:
{question}

Rules:

- Never invent data.
- Use only the dataset.
- Use conversation history to understand words
  such as "it", "its", "that", and "this".
- Calculate answers from the dataset.
- Give concise answers.
- Include the actual region, product or category
  name when appropriate.
"""


            try:

                with st.spinner(
                    "🤖 Analyzing..."
                ):

                    response = (
                        client.models
                        .generate_content(
                            model="gemini-3.6-flash",
                            contents=prompt
                        )
                    )


                answer = (
                    response.text
                    .strip()
                )


            except Exception as e:

                answer = (
                    f"❌ Gemini error: {e}"
                )

        else:

            answer = (
                "⚠️ Gemini API is not configured."
            )


    # ========================================================
    # DISPLAY ANSWER
    # ========================================================

    st.session_state.chat_history.append({

        "role": "assistant",

        "content": answer
    })


    with st.chat_message("assistant"):

        st.markdown(answer)
