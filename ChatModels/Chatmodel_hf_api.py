# pip install langchain-huggingface python-dotenv huggingface_hub

import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# Load .env file containing HUGGINGFACEHUB_API_TOKEN=hf_xxx
load_dotenv()

# Ensure token is available (optional safety check)
assert os.getenv("HUGGINGFACEHUB_API_TOKEN"), "Missing HUGGINGFACEHUB_API_TOKEN in environment"


llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation",
    max_new_tokens=128,
    do_sample=False,
    temperature=0.2,
)

chat = ChatHuggingFace(llm=llm)

result = chat.invoke("What is the capital of India?")
print(result.content)
