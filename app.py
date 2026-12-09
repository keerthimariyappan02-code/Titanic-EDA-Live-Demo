import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Titanic EDA Dashboard",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Titanic Exploratory Data Analysis")
st.write("An interactive dashboard to explore Titanic passenger data.")

@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
    return pd.read_csv(url)

try:
    df = load_data()

    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Choose a section",
        ["Overview", "Survival Analysis", "Data Quality", "Dataset"]
    )

    if page == "Overview":
        st.header("Dataset Overview")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Passengers", len(df))
        col2.metric("Survived", int(df["survived"].sum()))
        col3.metric("Survival Rate", f"{df['survived'].mean()*100:.1f}%")

        st.subheader("Dataset Information")
        st.write("Rows and columns:", df.shape)
        st.write("Statistical Summary")
        st.dataframe(df.describe())

    elif page == "Survival Analysis":
        st.header("Passenger Survival Analysis")

        st.subheader("Survival by Gender")
        gender = df.groupby("sex")["survived"].mean() * 100
        st.bar_chart(gender)

        st.subheader("Survival by Passenger Class")
        pclass = df.groupby("pclass")["survived"].mean() * 100
        st.bar_chart(pclass)

        st.subheader("Survival by Age Group")
        age_df = df.dropna(subset=["age"]).copy()
        age_df["Age Group"] = pd.cut(
            age_df["age"],
            bins=[0, 12, 18, 35, 60, 100],
            labels=["Child", "Teenager", "Adult", "Middle Age", "Senior"]
        )
        age_survival = age_df.groupby(
            "Age Group", observed=False
        )["survived"].mean() * 100
        st.bar_chart(age_survival)

    elif page == "Data Quality":
        st.header("Data Quality Analysis")

        st.subheader("Missing Values")
        st.dataframe(df.isnull().sum().to_frame("Missing Values"))

        st.subheader("Duplicate Records")
        st.write("Total duplicate rows:", df.duplicated().sum())

        st.subheader("Column Data Types")
        st.write(df.dtypes.astype(str).to_frame("Data Type"))

    elif page == "Dataset":
        st.header("Titanic Dataset")
        st.dataframe(df, use_container_width=True)

        st.download_button(
            "Download Dataset",
            df.to_csv(index=False),
            "titanic_dataset.csv",
            "text/csv"
        )

except Exception as e:
    st.error(f"Unable to load the dataset: {e}")
