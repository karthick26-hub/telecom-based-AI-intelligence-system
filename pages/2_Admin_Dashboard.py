
import streamlit as st
import pandas as pd
import plotly.express as px

from database import fetch_feedback


# -----------------------------------
# Page Configuration
# MUST BE FIRST STREAMLIT COMMAND
# -----------------------------------

st.set_page_config(
    page_title="Telecom AI Admin Dashboard",
    page_icon="📊",
    layout="wide"
)


# -----------------------------------
# Authentication Check
# -----------------------------------

if not st.session_state.get("logged_in", False):
    st.switch_page("app.py")

if st.session_state.get("role") != "Admin":
    st.error("Access Denied")
    st.stop()


# -----------------------------------
# Dashboard Title
# -----------------------------------

st.title("📊 Telecom AI Admin Dashboard")

st.markdown(
    """
    Monitor telecom customer complaints,
    sentiment analytics, and service category trends.
    """
)


# -----------------------------------
# Logout
# -----------------------------------

if st.sidebar.button("Logout"):

    st.session_state.logged_in = False
    st.session_state.role = None

    st.switch_page("app.py")


# -----------------------------------
# Fetch Database Data
# -----------------------------------

try:
    data = fetch_feedback()

    columns = [
        "ID",
        "Complaint",
        "Sentiment",
        "Category",
        "AI_Response",
        "Timestamp"
    ]

    df = pd.DataFrame(
        data if data is not None else [],
        columns=columns
    )

except Exception as e:

    st.error("Unable to fetch complaint data from the database.")
    st.exception(e)
    st.stop()


# -----------------------------------
# Dashboard Metrics
# -----------------------------------

total_complaints = len(df)

positive_count = len(
    df[df["Sentiment"] == "Positive"]
)

negative_count = len(
    df[df["Sentiment"] == "Negative"]
)

neutral_count = len(
    df[df["Sentiment"] == "Neutral"]
)


col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Complaints",
        total_complaints
    )

with col2:
    st.metric(
        "Positive",
        positive_count
    )

with col3:
    st.metric(
        "Neutral",
        neutral_count
    )

with col4:
    st.metric(
        "Negative",
        negative_count
    )


st.markdown("---")


# -----------------------------------
# Check Database Records
# -----------------------------------

if df.empty:

    st.info(
        "No customer complaints have been recorded yet. "
        "Analyze a complaint through the User Portal "
        "to populate the Admin Dashboard."
    )

else:

    # -----------------------------------
    # Sentiment Distribution Chart
    # -----------------------------------

    st.subheader("Sentiment Distribution")

    fig1 = px.pie(
        df,
        names="Sentiment",
        title="Customer Sentiment Analysis",
        hole=0.35
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )


    # -----------------------------------
    # Service Category Distribution
    # -----------------------------------

    st.subheader("Service Category Distribution")

    fig2 = px.bar(
        df,
        x="Category",
        color="Sentiment",
        title="Telecom Service Complaints",
        barmode="group"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )


    # -----------------------------------
    # Complaint History Table
    # -----------------------------------

    st.subheader("Complaint History")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


    # -----------------------------------
    # Latest Complaints
    # -----------------------------------

    st.subheader("Latest Complaints")

    latest_df = df.copy()

    latest_df["_sort_timestamp"] = pd.to_datetime(
        latest_df["Timestamp"],
        errors="coerce"
    )

    latest_df = latest_df.sort_values(
        by="_sort_timestamp",
        ascending=False,
        na_position="last"
    ).head(5)

    for _, row in latest_df.iterrows():

        with st.expander(
            f"{row['Category']} | {row['Sentiment']}"
        ):

            st.write(
                f"**Complaint:** {row['Complaint']}"
            )

            st.write(
                f"**AI Response:** {row['AI_Response']}"
            )

            st.write(
                f"**Timestamp:** {row['Timestamp']}"
            )


# -----------------------------------
# Footer
# -----------------------------------

st.markdown("---")

st.caption(
    "Telecom AI Brand Intelligence System | "
    "Admin Analytics Dashboard"
)
