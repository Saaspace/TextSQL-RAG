from langchain_community.llms import Ollama
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain.agents import AgentType
llm = Ollama(model = "llama3")
db = SQLDatabase.from_uri("sqlite:///chinook.db", sample_rows_in_table_info = 3)
agent_executor = create_sql_agent(llm, db = db, agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose = True)
question= input("Enter the question: ")
agent_executor.invoke(question)