import anthropic


def build_prompt(cluster_id: int, profile: dict, recommendations: list[str]) -> str:
    profile_str = "\n".join(f"  - {k}: {v:.2f}" for k, v in profile.items())
    recs_str = "\n".join(f"  {i+1}. {r}" for i, r in enumerate(recommendations))
    return (
        f"Eres un experto en marketing de telecomunicaciones.\n\n"
        f"El cluster {cluster_id} tiene el siguiente perfil de cliente:\n{profile_str}\n\n"
        f"Recomendaciones preliminares:\n{recs_str}\n\n"
        f"Redacta un mensaje comercial personalizado (máx. 120 palabras) para retener a estos clientes "
        f"y aumentar su satisfacción. Usa un tono cercano y profesional."
    )


def generate_message(cluster_id: int, profile: dict, recommendations: list[str], model: str = "claude-sonnet-4-6") -> str:
    client = anthropic.Anthropic()
    prompt = build_prompt(cluster_id, profile, recommendations)
    message = client.messages.create(
        model=model,
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text
