import streamlit as st

from dashboard.model_loader import ArtifactUnavailableError, load_metadata
from dashboard.views.bike import render_bike
from dashboard.views.churn import render_churn
from dashboard.views.home import render_home


st.set_page_config(
    page_title="Do dado à decisão · Trilha 3",
    page_icon="📊",
    layout="wide",
)

st.sidebar.title("Trilha 3")
page = st.sidebar.radio(
    "Navegação",
    ["Visão geral", "Churn", "Bike Sharing"],
)
st.sidebar.caption("Projeto acadêmico · Aprendizagem de Máquina 2026.2")

try:
    metadata = load_metadata()
except ArtifactUnavailableError as error:
    metadata = {}
    st.warning(str(error))

if page == "Churn":
    render_churn(metadata)
elif page == "Bike Sharing":
    render_bike(metadata)
else:
    render_home(metadata)
