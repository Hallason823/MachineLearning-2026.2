import numpy as np
import streamlit as st

from dashboard.config import (
    CONTRACT_OPTIONS,
    INTERNET_ADDON_OPTIONS,
    INTERNET_OPTIONS,
    MULTIPLE_LINES_OPTIONS,
    PAYMENT_OPTIONS,
    YES_NO_OPTIONS,
)
from dashboard.feature_builders import build_churn_features
from dashboard.model_loader import load_churn_model
from dashboard.prediction_service import predict_churn


def _service_select(label, key, disabled=False):
    return st.selectbox(
        label,
        INTERNET_ADDON_OPTIONS,
        key=key,
        disabled=disabled,
        index=1 if disabled else 0,
    )


def render_churn(metadata):
    st.title("Priorização de clientes para retenção")
    st.write(
        "Informe o perfil do cliente para estimar a probabilidade de churn. "
        "O resultado deve somente ordenar uma fila de atendimento de baixo risco."
    )

    with st.form("churn_prediction_form"):
        st.markdown("### Perfil")
        profile_columns = st.columns(4)
        with profile_columns[0]:
            gender = st.selectbox("Gênero", ["Female", "Male"], format_func=lambda x: "Feminino" if x == "Female" else "Masculino")
        with profile_columns[1]:
            seniorcitizen = int(st.checkbox("Cliente idoso"))
        with profile_columns[2]:
            partner = st.selectbox("Possui parceiro(a)", YES_NO_OPTIONS)
        with profile_columns[3]:
            dependents = st.selectbox("Possui dependentes", YES_NO_OPTIONS)
        tenure = st.slider("Tempo de permanência (meses)", 0, 72, 12)

        st.markdown("### Serviços")
        phoneservice = st.selectbox("Serviço telefônico", YES_NO_OPTIONS)
        multiplelines = st.selectbox(
            "Múltiplas linhas",
            MULTIPLE_LINES_OPTIONS,
            index=1 if phoneservice == "No" else 0,
            disabled=phoneservice == "No",
        )
        internetservice = st.selectbox("Serviço de internet", INTERNET_OPTIONS)
        without_internet = internetservice == "No"

        service_columns = st.columns(3)
        with service_columns[0]:
            onlinesecurity = _service_select("Segurança online", "onlinesecurity", without_internet)
            onlinebackup = _service_select("Backup online", "onlinebackup", without_internet)
        with service_columns[1]:
            deviceprotection = _service_select("Proteção do dispositivo", "deviceprotection", without_internet)
            techsupport = _service_select("Suporte técnico", "techsupport", without_internet)
        with service_columns[2]:
            streamingtv = _service_select("Streaming de TV", "streamingtv", without_internet)
            streamingmovies = _service_select("Streaming de filmes", "streamingmovies", without_internet)

        st.markdown("### Contrato e cobrança")
        billing_columns = st.columns(3)
        with billing_columns[0]:
            contract = st.selectbox("Contrato", CONTRACT_OPTIONS)
            paperlessbilling = st.selectbox("Fatura digital", YES_NO_OPTIONS)
        with billing_columns[1]:
            paymentmethod = st.selectbox("Forma de pagamento", PAYMENT_OPTIONS)
        with billing_columns[2]:
            monthlycharges = st.number_input(
                "Cobrança mensal (US$)", min_value=0.0, max_value=200.0, value=65.0, step=0.5
            )
            missing_total = st.checkbox("Cobrança total não informada")
            totalcharges = st.number_input(
                "Cobrança total (US$)",
                min_value=0.0,
                max_value=10000.0,
                value=float(monthlycharges * max(tenure, 1)),
                step=1.0,
                disabled=missing_total,
            )

        submitted = st.form_submit_button("Estimar risco", type="primary")

    if not submitted:
        return

    values = {
        "gender": gender,
        "seniorcitizen": seniorcitizen,
        "partner": partner,
        "dependents": dependents,
        "tenure": tenure,
        "phoneservice": phoneservice,
        "multiplelines": multiplelines,
        "internetservice": internetservice,
        "onlinesecurity": onlinesecurity,
        "onlinebackup": onlinebackup,
        "deviceprotection": deviceprotection,
        "techsupport": techsupport,
        "streamingtv": streamingtv,
        "streamingmovies": streamingmovies,
        "contract": contract,
        "paperlessbilling": paperlessbilling,
        "paymentmethod": paymentmethod,
        "monthlycharges": monthlycharges,
        "totalcharges": np.nan if missing_total else totalcharges,
    }

    try:
        features = build_churn_features(values)
        threshold = metadata["churn"]["threshold"]
        result = predict_churn(load_churn_model(), features, threshold)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        st.error(str(error))
        return

    result_column, threshold_column = st.columns(2)
    result_column.metric("Probabilidade estimada de churn", f"{result.probability:.1%}")
    threshold_column.metric("Limiar de priorização", f"{result.threshold:.1%}")

    if result.prioritize_retention:
        st.warning(
            "Priorizar para uma ação de retenção de baixo risco. "
            "Isso não significa que o cliente certamente cancelará."
        )
    else:
        st.success(
            "Não priorizar neste momento. O cliente ainda pode cancelar; "
            "o modelo não elimina o risco."
        )

    st.caption(
        "No teste, o ponto de operação encontrou aproximadamente 79 de cada 100 "
        "cancelamentos e acertou aproximadamente 52 de cada 100 alertas."
    )
    with st.expander("Uso responsável"):
        st.write(
            "A previsão não deve decidir preço, benefício, atendimento ou restrição de serviço. "
            "Gênero, idade e outras variáveis podem reproduzir desigualdades. Antes de qualquer uso "
            "real, é necessário avaliar erros por grupo e retreinar com dados recentes da operadora."
        )
