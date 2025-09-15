from langchain_community.llms import Ollama
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain.agents import AgentType
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate, ChatPromptTemplate
from langchain_core.prompts import SystemMessagePromptTemplate
from langchain_community.tools.sql_database.tool import (
    QuerySQLDataBaseTool,
    InfoSQLDatabaseTool,
    ListSQLDatabaseTool,
    QuerySQLCheckerTool,
)

# Step 1: Initialize the LLM
def initialize_llm(model_name="llama3"):
    """Initialize the language model."""
    return Ollama(model=model_name)

# Step 2: Connect to the database
def initialize_database(db_uri="sqlite:///chinook.db"):
    """Create an SQLDatabase instance."""
    return SQLDatabase.from_uri(db_uri, sample_rows_in_table_info=3)

# Step 3: Define examples for few-shot learning
def get_examples():
    """Return a list of examples for the FewShotPromptTemplate."""
    return [
        {"input": "List all artists.", "query": "SELECT * FROM Artist;"},
        {"input": "Find all albums for the artist 'AC/DC'.",
         "query": "SELECT * FROM Album WHERE ArtistId = (SELECT ArtistId FROM Artist WHERE Name = 'AC/DC');"},
        {"input": "List all tracks in the 'Rock' genre.",
         "query": "SELECT * FROM Track WHERE GenreId = (SELECT GenreId FROM Genre WHERE Name = 'Rock');"},
        {"input": "Find the total duration of all tracks.",
         "query": "SELECT SUM(Milliseconds) FROM Track;"},
        {"input": "List all customers from Canada.", "query": "SELECT * FROM Customer WHERE Country = 'Canada';"},
        {"input": "How many tracks are there in the album with ID 5?",
         "query": "SELECT COUNT(*) FROM Track WHERE AlbumId = 5;"},
        {"input": "Find the total number of invoices.", "query": "SELECT COUNT(*) FROM Invoice;"},
        {"input": "List all tracks that are longer than 5 minutes.",
         "query": "SELECT * FROM Track WHERE Milliseconds > 300000;"},
        {"input": "Who are the top 5 customers by total purchase?",
         "query": "SELECT CustomerId, SUM(Total) AS TotalPurchase FROM Invoice GROUP BY CustomerId ORDER BY TotalPurchase DESC LIMIT 5;"},
        {"input": "Which albums are from the year 2000?",
         "query": "SELECT * FROM Album WHERE strftime('%Y', ReleaseDate) = '2000';"},
        {"input": "How many employees are there?",
         "query": 'SELECT COUNT(*) FROM "Employee"'},
    ]

# Step 4: Initialize the example selector
def initialize_example_selector(examples, embeddings):
    """Create a SemanticSimilarityExampleSelector."""
    return SemanticSimilarityExampleSelector.from_examples(
        examples,
        embeddings,
        FAISS,
        k=3,
        input_keys=["input"],
    )

# Step 5: Construct the prompt
def create_prompt(example_selector):
    """Create a dynamic few-shot prompt template."""
    system_prefix = """
    Answer the following questions as best you can. You have access to the following tools:

    {tools}

    Use the following format:

    Question: the input question you must answer
    Thought: you should always think about what to do
    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action
    ... (this Thought/Action/Action Input/Observation can repeat N times)
    Thought: I now know the final answer
    Final Answer: the final answer to the original input question

    Here are some examples of user inputs and their corresponding SQL queries:
    """
    suffix = """
    Begin!

    Question: {input}
    Thought:{agent_scratchpad}
    """
    dynamic_few_shot_prompt_template = FewShotPromptTemplate(
        example_selector=example_selector,
        example_prompt=PromptTemplate.from_template(
            "User input: {input}\nSQL query: {query}"
        ),
        input_variables=["input"],
        prefix=system_prefix,
        suffix=suffix,
    )
    return ChatPromptTemplate.from_messages(
        [SystemMessagePromptTemplate(prompt=dynamic_few_shot_prompt_template)]
    )

# Step 6: Initialize tools
def initialize_tools(db, llm):
    """Create SQL database tools."""
    sql_db_query = QuerySQLDataBaseTool(db=db)
    sql_db_schema = InfoSQLDatabaseTool(db=db)
    sql_db_list_tables = ListSQLDatabaseTool(db=db)
    sql_db_query_checker = QuerySQLCheckerTool(db=db, llm=llm)
    return [sql_db_query, sql_db_schema, sql_db_list_tables, sql_db_query_checker]

# Step 7: Create an agent executor
def create_agent_executor(llm, db):
    """Create the SQL agent executor."""
    return create_sql_agent(
        llm,
        db=db,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
    )

# Main execution flow
def main():
    # Initialize components
    llm = initialize_llm()
    db = initialize_database()
    examples = get_examples()
    embeddings = OllamaEmbeddings(model="llama3")
    example_selector = initialize_example_selector(examples, embeddings)
    prompt = create_prompt(example_selector)
    tools = initialize_tools(db, llm)

    # Format prompt
    prompt_val = prompt.invoke(
        {
            "input": "How many artists are there?",
            "tool_names": [tool.name for tool in tools],
            "tools": [tool.name + " - " + tool.description.strip() for tool in tools],
            "agent_scratchpad": [],
        }
    )
    
    # Create agent executor
    agent_executor = create_agent_executor(llm, db)
    
    # Execute the agent
    question = input("Enter the question: ")
    agent_executor.invoke(question)

# Run the main function
if __name__ == "__main__":
    main()
