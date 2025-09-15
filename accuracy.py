from langchain_community.llms import Ollama
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain.agents import AgentType

def initialize_llm(model_name="llama3"):
    return Ollama(model=model_name)

def initialize_database(db_uri="sqlite:///chinook.db"):
    return SQLDatabase.from_uri(db_uri, sample_rows_in_table_info=3)

def create_agent_executor(llm, db):
    return create_sql_agent(
        llm,
        db=db,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=False,
    )

def evaluate_agent(agent_executor, test_cases):
    correct = 0
    total = len(test_cases)

    for idx, (question, expected_query) in enumerate(test_cases.items(), 1):
        try:
            result = agent_executor.invoke({"input": question})
            generated_query = result['query']
            if generated_query.strip().lower() == expected_query.strip().lower():
                correct += 1
            else:
                print(f"Test {idx}: Incorrect\nExpected: {expected_query}\nGenerated: {generated_query}\n")
        except Exception as e:
            print(f"Error in Test Case {idx}: {e}")
    
    accuracy = (correct / total) * 100
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{total})")

def main():
    llm = initialize_llm()
    db = initialize_database()
    agent_executor = create_agent_executor(llm, db)

    test_cases = {
        "List all tracks in the 'Rock' genre.": "SELECT * FROM Track WHERE GenreId = (SELECT GenreId FROM Genre WHERE Name = 'Rock') LIMIT 5;",
        "Find all albums for the artist 'AC/DC'.": "SELECT * FROM Album WHERE ArtistId = (SELECT ArtistId FROM Artist WHERE Name = 'AC/DC') LIMIT 5;",
        "List all customers from Canada.": "SELECT * FROM Customer WHERE Country = 'Canada' LIMIT 5;",
        "Find the total number of invoices.": "SELECT COUNT(*) FROM Invoice;",
        "List employees in Sales department.": "SELECT * FROM Employee WHERE Title LIKE '%Sales%' LIMIT 5;",
        "Which albums were released in 2000?": "SELECT * FROM Album WHERE strftime('%Y', ReleaseDate) = '2000' LIMIT 5;",
        "How many tracks are longer than 5 minutes?": "SELECT COUNT(*) FROM Track WHERE Milliseconds > 300000;",
        "Find the top 5 customers by purchase amount.": "SELECT CustomerId, SUM(Total) AS TotalPurchase FROM Invoice GROUP BY CustomerId ORDER BY TotalPurchase DESC LIMIT 5;",
        "How many tracks are in the album with ID 5?": "SELECT COUNT(*) FROM Track WHERE AlbumId = 5;",
        "Find employees hired after 2005.": "SELECT * FROM Employee WHERE HireDate > '2005-01-01' LIMIT 5;",
    }

    evaluate_agent(agent_executor, test_cases)

if __name__ == "__main__":
    main()
