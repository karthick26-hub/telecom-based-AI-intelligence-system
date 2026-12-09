
import streamlit as st

# -----------------------------------
# Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="Telecom AI Brand Intelligence System",
    page_icon="📡",
    layout="centered"
)


# -----------------------------------
# Initialize Session State
# -----------------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "role" not in st.session_state:
    st.session_state.role = None


# -----------------------------------
# Application Title
# -----------------------------------

st.title("📡 Telecom AI Brand Intelligence System")

st.markdown(
    """
    Welcome to the **Telecom AI Brand Intelligence System**.

    An AI-powered platform for analyzing telecom customer
    feedback using:

    - BERT Transformer
    - Sentiment Analysis
    - Service Category Detection
    - RAG Architecture
    - FAISS Vector Search
    """
)

st.markdown("---")


# -----------------------------------
# Login Form
# -----------------------------------

st.subheader("🔐 User Authentication")

with st.form("login_form"):

    username = st.text_input(
        "Username",
        placeholder="Enter your username"
    )

    password = st.text_input(
        "Password",
        type="password",
        placeholder="Enter your password"
    )

    role = st.selectbox(
        "Select Role",
        ["User", "Admin"]
    )

    login_button = st.form_submit_button(
        "Login",
        use_container_width=True
    )


# -----------------------------------
# Authentication
# -----------------------------------

if login_button:

    # Demo User Authentication
    if (
        username == "user"
        and password == "user123"
        and role == "User"
    ):

        st.session_state.logged_in = True
        st.session_state.role = "User"

        st.success("User Login Successful!")

        st.switch_page("pages/1_User_Portal.py")


    # Demo Admin Authentication
    elif (
        username == "admin"
        and password == "admin123"
        and role == "Admin"
    ):

        st.session_state.logged_in = True
        st.session_state.role = "Admin"

        st.success("Admin Login Successful!")

        st.switch_page("pages/2_Admin_Dashboard.py")


    # Invalid Credentials
    else:

        st.error(
            "Invalid username, password, or selected role."
        )


# -----------------------------------
# Demo Credentials
# -----------------------------------

with st.expander("View Demo Login Credentials"):

    st.markdown(
        """
        **User Account**

        - Username: `user`
        - Password: `user123`

        **Admin Account**

        - Username: `admin`
        - Password: `admin123`
        """
    )


# -----------------------------------
# Footer
# -----------------------------------

st.markdown("---")

st.caption(
    "Telecom AI Brand Intelligence System | "
    "Powered by BERT + RAG + Streamlit"
)
