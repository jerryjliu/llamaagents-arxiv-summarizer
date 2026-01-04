import os

import httpx
from llama_cloud.client import AsyncLlamaCloud
from llama_cloud_services import LlamaParse
from llama_cloud_services.beta.agent_data import AsyncAgentDataClient, ExtractedData
from llama_index.llms.openai import OpenAI

from .config import EXTRACTED_DATA_COLLECTION, PaperSummary
from .testing_utils import FakeLlamaCloudServer

# Deployed agents infer their name from the deployment name
agent_name = os.getenv("LLAMA_DEPLOY_DEPLOYMENT_NAME")
# Required for all llama cloud calls
api_key = os.getenv("LLAMA_CLOUD_API_KEY")
# Optional: for running against a different environment
base_url = os.getenv("LLAMA_CLOUD_BASE_URL")
project_id = os.getenv("LLAMA_DEPLOY_PROJECT_ID")

if os.getenv("FAKE_LLAMA_CLOUD"):
    fake = FakeLlamaCloudServer().install()
else:
    fake = None


def get_llama_cloud_client() -> AsyncLlamaCloud:
    return AsyncLlamaCloud(
        base_url=base_url,
        token=api_key,
        httpx_client=httpx.AsyncClient(
            timeout=60, headers={"Project-Id": project_id} if project_id else None
        ),
    )


def get_llama_parse() -> LlamaParse:
    return LlamaParse(
        api_key=api_key,
        base_url=base_url,
        verbose=False,
        language="en",
    )


def get_llm() -> OpenAI:
    return OpenAI(model="gpt-4o")


def get_data_client() -> AsyncAgentDataClient[ExtractedData[PaperSummary]]:
    return AsyncAgentDataClient(
        deployment_name=agent_name,
        collection=EXTRACTED_DATA_COLLECTION,
        type=ExtractedData[PaperSummary],
        client=get_llama_cloud_client(),
    )
