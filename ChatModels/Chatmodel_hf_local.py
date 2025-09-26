# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
# pip install transformers langchain-huggingface

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# Build a local Transformers text-generation pipeline (uses PyTorch under the hood)
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(
        temperature=0.2,
        max_new_tokens=128,
        do_sample=False,
        repetition_penalty=1.1,
    ),
)

chat = ChatHuggingFace(llm=llm)

result = chat.invoke("What is the capital of India?")
print(result.content)
