import os

import httpx
from llama_cloud.client import AsyncLlamaCloud
from llama_cloud_services import LlamaParse
from llama_cloud_services.beta.agent_data import AsyncAgentDataClient, ExtractedData
from llama_index.llms.openai import OpenAI

from .config import EXTRACTED_DATA_COLLECTION, PaperSummarySchema
from .testing_utils import FakeLlamaCloudServer

# Deployed agents may infer their name from the deployment name
agent_name = os.getenv("LLAMA_DEPLOY_DEPLOYMENT_NAME")

# Required for all LlamaCloud calls
api_key = os.getenv("LLAMA_CLOUD_API_KEY")
base_url = os.getenv("LLAMA_CLOUD_BASE_URL")
project_id = os.getenv("LLAMA_DEPLOY_PROJECT_ID")

# OpenAI for summarization
openai_api_key = os.getenv("OPENAI_API_KEY")

if os.getenv("FAKE_LLAMA_CLOUD"):
    fake: FakeLlamaCloudServer | None = FakeLlamaCloudServer().install()
else:
    fake = None


def get_llama_parse() -> LlamaParse:
    """Get a LlamaParse client for parsing PDFs."""
    return LlamaParse(
        api_key=api_key,
        base_url=base_url,
        verbose=False,
        language="en",
    )


def get_llm() -> OpenAI:
    """Get an OpenAI LLM for summarization."""
    return OpenAI(model="gpt-4o", api_key=openai_api_key)


def get_data_client() -> AsyncAgentDataClient[ExtractedData[PaperSummarySchema]]:
    """Get an async client for storing paper summaries."""
    return AsyncAgentDataClient(
        deployment_name=agent_name,
        collection=EXTRACTED_DATA_COLLECTION,
        type=ExtractedData[PaperSummarySchema],
        client=get_llama_cloud_client(),
    )


def get_llama_cloud_client() -> AsyncLlamaCloud:
    """Get a base LlamaCloud client."""
    return AsyncLlamaCloud(
        base_url=base_url,
        token=api_key,
        httpx_client=httpx.AsyncClient(
            timeout=60, headers={"Project-Id": project_id} if project_id else None
        ),
    )
