"""OpenInference semantic-convention attribute keys.

Declared as literals rather than imported constants so that tracing keeps working
across openinference-semantic-conventions releases. These strings are what the
Arize Phoenix UI reads to populate its LLM, embedding and retrieval views.
"""

SPAN_KIND = "openinference.span.kind"

INPUT_VALUE = "input.value"
INPUT_MIME_TYPE = "input.mime_type"
OUTPUT_VALUE = "output.value"
METADATA = "metadata"
SESSION_ID = "session.id"

# LLM
LLM_MODEL_NAME = "llm.model_name"
LLM_PROVIDER = "llm.provider"
LLM_SYSTEM = "llm.system"
LLM_INVOCATION_PARAMETERS = "llm.invocation_parameters"
LLM_TOKEN_COUNT_PROMPT = "llm.token_count.prompt"
LLM_TOKEN_COUNT_COMPLETION = "llm.token_count.completion"
LLM_TOKEN_COUNT_TOTAL = "llm.token_count.total"

# Prompt management (PromptOps)
LLM_PROMPT_TEMPLATE = "llm.prompt_template.template"
LLM_PROMPT_TEMPLATE_VERSION = "llm.prompt_template.version"
LLM_PROMPT_TEMPLATE_VARIABLES = "llm.prompt_template.variables"


def llm_input_message(index: int, field: str) -> str:
    return f"llm.input_messages.{index}.message.{field}"


def llm_output_message(index: int, field: str) -> str:
    return f"llm.output_messages.{index}.message.{field}"


# Embeddings
EMBEDDING_MODEL_NAME = "embedding.model_name"


def embedding_field(index: int, field: str) -> str:
    return f"embedding.embeddings.{index}.embedding.{field}"


# Retrieval
def retrieval_document(index: int, field: str) -> str:
    return f"retrieval.documents.{index}.document.{field}"


# Tools
TOOL_NAME = "tool.name"
TOOL_DESCRIPTION = "tool.description"


class SpanKind:
    CHAIN = "CHAIN"
    LLM = "LLM"
    EMBEDDING = "EMBEDDING"
    RETRIEVER = "RETRIEVER"
    RERANKER = "RERANKER"
    AGENT = "AGENT"
    TOOL = "TOOL"
    GUARDRAIL = "GUARDRAIL"
