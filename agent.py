import os
from langchain_community.utilities import SQLDatabase
from langchain_community.llms import Ollama

langsmith_api_key = os.environ.get("LANGSMITH_API_KEY")

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Local SQL Agent"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGCHAIN_API_KEY"] = langsmith_api_key

llm = Ollama(model = "llama3")
db = SQLDatabase.from_uri("sqlite:///chinook.db", sample_rows_in_table_info = 3)

print(db.table_info)