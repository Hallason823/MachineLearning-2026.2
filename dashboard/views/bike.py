from datetime import date

import streamlit as st

from dashboard.config import SEASON_OPTIONS, WEATHER_OPTIONS
from dashboard.feature_builders import build_bike_features
from dashboard.model_loader import load_bike_model
from dashboard.prediction_service import predict_bike


def render_bike(metadata):
    st.title("Simulador histórico de demanda de bicicletas")
    st.write(
        "Estime a demanda total de bicicletas em uma hora do período coberto pela base. "
        "O modelo conhece somente Washington, D.C., em 2011 e 2012."
    )

    with st.form("bike_prediction_form"):
        date_column, hour_column = st.columns(2)
        with date_column:
            prediction_date = st.date_input(
                "Data",
                value=date(2012, 6, 1),
                min_value=date(2011, 1, 1),
                max_value=date(2012, 12, 31),
            )
        with hour_column:
            hour = st.slider("Hora", min_value=0, max_value=23, value=8)

        season_label = st.selectbox("Estação", list(SEASON_OPTIONS))
        weather_label = st.selectbox("Condição climática", list(WEATHER_OPTIONS))
        holiday = st.checkbox("É feriado")

        temperature_column, humidity_column, wind_column = st.columns(3)
        with temperature_column:
            temperature = st.number_input(
                "Temperatura (°C)", min_value=-8.0, max_value=39.0, value=22.0, step=0.5
            )
        with humidity_column:
            humidity = st.number_input(
                "Umidade (%)", min_value=0.0, max_value=100.0, value=60.0, step=1.0
            )
        with wind_column:
            wind_speed = st.number_input(
                "Vento (km/h)", min_value=0.0, max_value=67.0, value=12.0, step=0.5
            )

        submitted = st.form_submit_button("Estimar demanda", type="primary")

    if not submitted:
        return

    try:
        features = build_bike_features(
            prediction_date=prediction_date,
            hour=hour,
            season=SEASON_OPTIONS[season_label],
            holiday=holiday,
            weather_situation=WEATHER_OPTIONS[weather_label],
            temperature_celsius=temperature,
            humidity_percent=humidity,
            wind_speed_kmh=wind_speed,
        )
        result = predict_bike(load_bike_model(), features)
    except (OSError, RuntimeError, ValueError) as error:
        st.error(str(error))
        return

    st.metric("Demanda estimada", f"{result.rentals} bicicletas por hora")
    if hour in (8, 17, 18):
        st.warning(
            "Este é um horário de pico. O modelo tende a subestimar alguns picos; "
            "a operação deve considerar uma margem de segurança."
        )
    st.caption(
        "Referência do teste: MAE de 59,0 bikes/h e RMSE de 87,7 bikes/h. "
        "A previsão é agregada e não informa em qual estação haverá demanda."
    )

    bike_metadata = metadata.get("bike", {})
    with st.expander("Como interpretar"):
        st.write(bike_metadata.get("limitation", "Modelo histórico limitado a 2011–2012."))
