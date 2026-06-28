import anthropic

_SKIP = {"umap_x", "umap_y", "cluster", "Churn_bin", "Churn_encoded", "tenure_bucket"}


def _profile_str(profile: dict) -> str:
    lines = []
    for k, v in profile.items():
        if k in _SKIP:
            continue
        lines.append(f"  - {k}: {v:.2f}" if isinstance(v, float) else f"  - {k}: {v}")
    return "\n".join(lines)


def _offers_str(offers: list[dict]) -> str:
    return "\n".join(
        f"  {i+1}. {o['name']} — {o['desc']} "
        f"(ventaja: {o['perk']}, gap de adopción vs. clientes retenidos: +{o['gap']*100:.0f}%)"
        for i, o in enumerate(offers)
    )


def stream_segment_narrative(
    cluster_id: int,
    profile: dict,
    offers: list[dict],
    model: str = "claude-sonnet-4-6",
):
    """
    Yields text tokens.
    Analytical description: who are these customers, what are their risks,
    and why do the recommended offers make sense for them.
    """
    prompt = (
        f"Eres un analista de datos de telecomunicaciones. "
        f"Analiza el perfil del segmento {cluster_id} y escribe 3-4 frases describiendo:\n"
        f"1. Quiénes son estos clientes (antigüedad, gasto, comportamiento).\n"
        f"2. Cuál es su principal riesgo de fuga y por qué.\n"
        f"3. Por qué las ofertas recomendadas son relevantes para este perfil específico.\n\n"
        f"Perfil medio del segmento:\n{_profile_str(profile)}\n\n"
        f"Ofertas recomendadas (basadas en clientes similares que permanecieron):\n"
        f"{_offers_str(offers)}\n\n"
        f"Responde en español, tono analítico y directo. Sin listas, solo prosa fluida."
    )
    client = anthropic.Anthropic()
    with client.messages.stream(
        model=model,
        max_tokens=400,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        yield from stream.text_stream


def stream_campaign_message(
    cluster_id: int,
    profile: dict,
    offers: list[dict],
    model: str = "claude-sonnet-4-6",
):
    """
    Yields text tokens.
    Commercial message to send to customers in this segment.
    References the specific offers and explains the value proposition.
    """
    prompt = (
        f"Eres un experto en retención de clientes de telecomunicaciones.\n\n"
        f"El segmento {cluster_id} tiene el siguiente perfil medio:\n{_profile_str(profile)}\n\n"
        f"Ofertas seleccionadas para este segmento:\n{_offers_str(offers)}\n\n"
        f"Redacta un mensaje comercial personalizado (máx. 130 palabras) para enviar a estos clientes. "
        f"Menciona las ofertas concretas y explica el beneficio que aportan a su situación. "
        f"Tono cercano y profesional, primera persona del plural. Sin asunto de email, solo el cuerpo."
    )
    client = anthropic.Anthropic()
    with client.messages.stream(
        model=model,
        max_tokens=350,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        yield from stream.text_stream


def generate_message(
    cluster_id: int,
    profile: dict,
    offers: list[dict],
    model: str = "claude-sonnet-4-6",
) -> str:
    """Non-streaming version — collects full text at once."""
    return "".join(stream_campaign_message(cluster_id, profile, offers, model))
