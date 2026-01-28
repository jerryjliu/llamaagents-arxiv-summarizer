import logging
import os
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from llama_cloud import AsyncLlamaCloud
from llama_index.llms.openai import OpenAI

from .testing_utils import FakeLlamaCloudServer

logger = logging.getLogger(__name__)

# deployed agents may infer their name from the deployment name
# Note: Make sure that an agent deployment with this name actually exists
# otherwise calls to get or set data will fail. You may need to adjust the `or `
# name for development
agent_name = os.getenv("LLAMA_DEPLOY_DEPLOYMENT_NAME")
# required for all llama cloud calls
api_key = os.getenv("LLAMA_CLOUD_API_KEY")
# get this in case running against a different environment than production
base_url = os.getenv("LLAMA_CLOUD_BASE_URL")
project_id = os.getenv("LLAMA_DEPLOY_PROJECT_ID")
# OpenAI for summarization
openai_api_key = os.getenv("OPENAI_API_KEY")
openai_model = os.getenv("OPENAI_MODEL", "gpt-4o")

if os.getenv("FAKE_LLAMA_CLOUD"):
    fake: FakeLlamaCloudServer | None = FakeLlamaCloudServer().install()
else:
    fake = None


# Mock LLM for testing - configured via set_mock_llm_response()
_mock_llm_response: dict[str, Any] | None = None


def set_mock_llm_response(response: dict[str, Any]) -> None:
    """Set the response data for the mock LLM during tests."""
    global _mock_llm_response
    _mock_llm_response = response


def get_llama_cloud_client() -> AsyncLlamaCloud:
    """Cloud services connection for file storage and processing."""
    return AsyncLlamaCloud(api_key=api_key, base_url=base_url)


def get_llm() -> OpenAI:
    """Language model for generating paper summaries."""
    if os.getenv("FAKE_LLAMA_CLOUD") and _mock_llm_response is not None:
        mock_llm = MagicMock(spec=OpenAI)

        def create_structured_llm(schema_class: type) -> MagicMock:
            # Create actual instance of the schema class with mock data
            mock_data_instance = schema_class.model_validate(_mock_llm_response)
            mock_response = MagicMock()
            mock_response.raw = mock_data_instance
            mock_structured_llm = MagicMock()
            mock_structured_llm.acomplete = AsyncMock(return_value=mock_response)
            return mock_structured_llm

        mock_llm.as_structured_llm.side_effect = create_structured_llm
        return mock_llm  # type: ignore[return-value]
    return OpenAI(model=openai_model, api_key=openai_api_key)
