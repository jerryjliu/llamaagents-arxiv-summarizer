import os

# Set FAKE_LLAMA_CLOUD before ANY imports
os.environ["FAKE_LLAMA_CLOUD"] = "true"
os.environ["LLAMA_CLOUD_API_KEY"] = "test-api-key"
