import streamlit as st


def render_home(metadata=None):
    st.title("Do dado à decisão")
    st.subheader("Trilha 3 · Mobilidade e assinaturas")
    st.write(
        "Esta aplicação transforma os modelos finais do projeto em duas demonstrações "
        "interativas: demanda horária de bicicletas e priorização de clientes para retenção."
    )

    regression_column, classification_column = st.columns(2)
    with regression_column:
        st.markdown("### Bike Sharing")
        st.metric("RMSE no teste", "87,7 bikes/h")
        st.write(
            "Simulação histórica da demanda total por hora em Washington, D.C., "
            "usando calendário e condições meteorológicas."
        )
    with classification_column:
        st.markdown("### Telco Churn")
        st.metric("Recall no teste", "79,4%")
        st.write(
            "Probabilidade de cancelamento usada para ordenar uma fila de retenção, "
            "com limiar escolhido somente no treino."
        )

    st.info(
        "Demonstração acadêmica. Os resultados apoiam decisões, mas não substituem "
        "avaliação humana nem devem ser usados diretamente em produção."
    )
    if metadata:
        generated_at = metadata.get("generated_at_utc")
        if generated_at:
            st.caption(f"Artefatos gerados em {generated_at}.")
