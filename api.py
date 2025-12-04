from livekit.plugins import openai
from dotenv import load_dotenv
load_dotenv()
import os

llm = openai.LLM(model="gpt-4.1-mini")
print(llm.chat("Hello"))
