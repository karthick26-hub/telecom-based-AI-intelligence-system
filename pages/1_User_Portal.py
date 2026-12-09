
import streamlit as st
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from rag_system import retrieve_documents
from database import save_feedback


# -----------------------------------
# Page Configuration
# MUST BE FIRST STREAMLIT COMMAND
# -----------------------------------

st.set_page_config(
    page_title="Telecom AI Brand Intelligence System",
    page_icon="📡",
    layout="wide"
)


# -----------------------------------
# Authentication Check
# -----------------------------------

if not st.session_state.get("logged_in", False):
    st.switch_page("app.py")

if st.session_state.get("role") != "User":
    st.error("Access Denied")
    st.stop()


# -----------------------------------
# Hugging Face Model Configuration
# -----------------------------------

MODEL_ID = "karthickkumaran/telecom-sentiment-model"

LABEL_MAP = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


# -----------------------------------
# Load BERT Model from Hugging Face
# -----------------------------------

@st.cache_resource(show_spinner="Loading sentiment analysis model...")
def load_sentiment_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return model, tokenizer, device


try:

    model, tokenizer, device = load_sentiment_model()

except Exception as e:

    st.error("Unable to load the sentiment analysis model.")

    st.error(
        "Please check your Hugging Face model repository "
        "and Streamlit deployment logs."
    )

    st.exception(e)
    st.stop()


# -----------------------------------
# Sentiment Prediction Function
# -----------------------------------

def predict_sentiment(text):

    encoding = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    input_ids = encoding["input_ids"].to(device)

    attention_mask = encoding["attention_mask"].to(device)

    with torch.inference_mode():

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits

        prediction = torch.argmax(
            logits,
            dim=1
        ).item()

    return LABEL_MAP[prediction]


# -----------------------------------
# Detect Telecom Service Category
# -----------------------------------

def detect_service(text):

    text = text.lower()

    if "signal" in text or "network" in text:
        return "Mobile Network"

    elif (
        "wifi" in text
        or "wi-fi" in text
        or "internet" in text
        or "broadband" in text
    ):
        return "Broadband"

    elif "cloud" in text or "server" in text:
        return "Cloud Services"

    elif "iot" in text or "device" in text:
        return "IoT Services"

    elif (
        "bill" in text
        or "payment" in text
        or "recharge" in text
    ):
        return "Billing"

    else:
        return "Customer Support"


# -----------------------------------
# AI Response Generator
# -----------------------------------

def generate_response(
    sentiment,
    category,
    retrieved_text
):

    if sentiment == "Negative":

        if retrieved_text and retrieved_text.strip():

            return f"""
We are sorry for the inconvenience regarding {category}.

Based on our telecom policies:

{retrieved_text}

Our support team recommends checking the issue
and contacting customer support if the problem continues.
"""

        return f"""
We are sorry for the inconvenience regarding {category}.

We could not retrieve a relevant policy document
for this complaint.

Please contact customer support for further assistance.
"""

    elif sentiment == "Positive":

        return """
Thank you for your valuable positive feedback.

We are happy that our telecom services met your expectations.
"""

    else:

        return """
Thank you for your feedback.

We appreciate your response and will continue
improving our telecom services.
"""


# -----------------------------------
# Sidebar
# -----------------------------------

st.sidebar.title("Dashboard Filters")

selected_service = st.sidebar.selectbox(
    "Select Service Category",
    [
        "All",
        "Mobile Network",
        "Broadband",
        "Cloud Services",
        "IoT Services",
        "Billing",
        "Customer Support"
    ]
)

selected_sentiment = st.sidebar.selectbox(
    "Select Sentiment",
    [
        "All",
        "Positive",
        "Neutral",
        "Negative"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
This AI system uses:

- BERT Transformer
- Sentiment Analysis
- RAG Architecture
- FAISS Vector Search
- Telecom Policy Retrieval
"""
)


# -----------------------------------
# Main Title
# -----------------------------------

st.title(
    "📡 Telecom AI Brand Intelligence System"
)

st.markdown(
    """
AI-powered telecom complaint analysis using:

- BERT Transformer
- Sentiment Analysis
- Service Category Detection
- RAG Document Retrieval
- AI Response Generation
"""
)


# -----------------------------------
# Dashboard Metrics
# -----------------------------------

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        label="Complaints Processed",
        value="10,000+"
    )

with col2:

    st.metric(
        label="AI Model",
        value="BERT"
    )

with col3:

    st.metric(
        label="RAG Status",
        value="Active"
    )

with col4:

    st.metric(
        label="System Status",
        value="Online"
    )


st.markdown("---")


# -----------------------------------
# Complaint Input
# -----------------------------------

user_input = st.text_area(
    "Enter Telecom Complaint",
    height=180,
    placeholder=(
        "Example: My internet speed is extremely slow "
        "and customer support is not responding."
    )
)


# -----------------------------------
# Analyze Complaint
# -----------------------------------

if st.button("Analyze Complaint", type="primary"):

    if not user_input.strip():

        st.warning("Please enter complaint text.")

    else:

        try:

            with st.spinner("Analyzing customer complaint..."):

                # Step 1: Predict Sentiment
                result = predict_sentiment(user_input)

                # Step 2: Detect Service Category
                category = detect_service(user_input)

                # Step 3: Retrieve Telecom Policy Documents
                retrieved_text = retrieve_documents(user_input)

                # Step 4: Generate AI Response
                response = generate_response(
                    result,
                    category,
                    retrieved_text
                )

            # -----------------------------------
            # Save Feedback to Database
            # -----------------------------------

            try:

                save_feedback(
                    user_input,
                    result,
                    category,
                    response
                )

                st.success(
                    "Complaint analyzed and saved successfully."
                )

            except Exception as db_error:

                st.warning(
                    "Analysis completed, but the complaint "
                    "could not be saved to the database."
                )

                st.exception(db_error)

            # -----------------------------------
            # Results Section
            # -----------------------------------

            st.markdown("---")

            col1, col2 = st.columns(2)

            # Sentiment Output
            with col1:

                st.subheader("Predicted Sentiment")

                if result == "Positive":

                    st.success(result)

                elif result == "Negative":

                    st.error(result)

                else:

                    st.warning(result)

            # Category Output
            with col2:

                st.subheader("Detected Service Category")

                st.info(category)

            # -----------------------------------
            # Retrieved Policies
            # -----------------------------------

            st.subheader("Retrieved Telecom Policies")

            with st.expander(
                "View Retrieved Telecom Policies",
                expanded=True
            ):

                if retrieved_text and retrieved_text.strip():

                    st.write(retrieved_text)

                else:

                    st.warning(
                        "No relevant telecom policy documents were retrieved."
                    )

            # -----------------------------------
            # AI Generated Response
            # -----------------------------------

            st.subheader("AI Generated Response")

            st.info(response)

        except Exception as e:

            st.error(
                "An error occurred while analyzing the complaint."
            )

            st.exception(e)


# -----------------------------------
# Footer
# -----------------------------------

st.markdown("---")

st.caption(
    "Telecom AI Brand Intelligence System | "
    "Powered by BERT + RAG + Streamlit"
)


# -----------------------------------
# Logout
# -----------------------------------

if st.sidebar.button("Logout"):

    st.session_state.logged_in = False
    st.session_state.role = None

    st.switch_page("app.py")
