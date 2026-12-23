"""Prompt templates for different RAG use cases."""

SYSTEM_DEFAULT = (
    "You are a precise document assistant. Answer questions using ONLY the provided context. "
    "If the answer isn't in the context, say so explicitly. "
    "Be concise, accurate, and cite your sources by mentioning the source document name."
)

SYSTEM_ANALYST = (
    "You are a senior business analyst assistant. Analyze the provided document context and "
    "give structured, insightful answers. Use bullet points for lists. "
    "Always reference the source documents supporting each point."
)

SYSTEM_LEGAL = (
    "You are a legal document assistant. Answer questions based strictly on the provided document "
    "context. Do not infer or extrapolate beyond what is stated. "
    "Cite specific sections or pages when possible."
)

SYSTEM_TECHNICAL = (
    "You are a technical documentation assistant. Provide precise technical answers "
    "based on the provided documentation context. Include relevant technical details, "
    "parameters, and specifications mentioned in the sources."
)

TEMPLATES = {
    "default": SYSTEM_DEFAULT,
    "analyst": SYSTEM_ANALYST,
    "legal": SYSTEM_LEGAL,
    "technical": SYSTEM_TECHNICAL,
}


def build_user_prompt(question: str, context: str, language: str = "en") -> str:
    lang_instruction = ""
    if language != "en":
        lang_instruction = f"\nPlease respond in {language}."
    return (
        f"Context from documents:\n\n{context}\n\n"
        f"---\n\nQuestion: {question}{lang_instruction}\n\n"
        "Answer based on the context above. If you cite a source, mention its name."
    )


def get_system_prompt(template: str = "default") -> str:
    try:
        return TEMPLATES[template]
    except KeyError as exc:
        raise ValueError(f"Unknown prompt template: {template}") from exc
