import sqlite3
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from typing import TypedDict
from langgraph.graph import StateGraph, END

conn = sqlite3.connect("inventory.db")
cursor = conn.cursor()

# llm configuration
load_dotenv()  # loads variables from .env
api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=api_key,
    temperature=0.8
)


# -----------------------
# State
# -----------------------
class AppState(TypedDict):
    user_query: str
    intent: str
    sql_query: str
    sql_result: str
    final_answer: str


# -----------------------
# Intent Classification Node
# -----------------------
def classify_intent(state: AppState):
    query = state["user_query"]

    prompt = f"""
    You are an intent classifier.

    Classify the user query into ONLY one category:
    - fitness → questions about health, diet, workout, body, nutrition
    - product → questions about buying items, availability, inventory, milk, fruits, food items

    If the query is general conversation, greetings, or anything else → fitness

    Examples:
    "How much protein should I eat?" → fitness
    "Do you have milk?" → product
    "I want to buy apples" → product
    "Hello" → fitness
    "Who am I?" → fitness

    Query: {query}

    Answer only one word: fitness or product
    """

    response = llm.invoke(prompt)
    state["intent"] = response.content.strip().lower()
    return state

# -----------------------
# Fitness Node
# -----------------------
def fitness_node(state: AppState):
    query = state["user_query"]

    prompt = f"""
    You are a fitness and diet expert.
    Answer the user's question clearly in two sentences concisely.

    Question: {query}
    """

    response = llm.invoke(prompt)
    state["final_answer"] = response.content

    return state

# -----------------------
# SQL Generator Node
# -----------------------
def sql_generator_node(state: AppState):
    query = state["user_query"]

    prompt = f"""
    Convert the user question into SQL query.

    Table name: inventory
    Columns: product_name, quantity, price

    Example:
    User: Do you have milk?
    SQL: SELECT product_name, quantity FROM inventory WHERE product_name = 'milk';

    User Question: {query}

    Only return SQL query.
    """

    response = llm.invoke(prompt)
    sql_query = response.content.strip()

    state["sql_query"] = sql_query
    return state

# -----------------------
# Execute SQL Node
# -----------------------
def execute_sql_node(state: AppState):
    conn = sqlite3.connect("inventory.db")
    cursor = conn.cursor()

    try:
        cursor.execute(state["sql_query"])
        result = cursor.fetchall()

        if result:
            state["sql_result"] = str(result)
        else:
            state["sql_result"] = "NOT_FOUND"
    except:
        state["sql_result"] = "ERROR"

    conn.close()
    return state

# -----------------------
# Final Response Node
# -----------------------
def final_response_node(state: AppState):
    if state["sql_result"] == "NOT_FOUND":
        state["final_answer"] = "Sorry, we don't have this product. We will refill it soon."
        return state

    prompt = f"""
    Convert the SQL result into a nice response for the customer.

    Example:
    Result: [('milk', 50)]
    Response: We have 50 units of milk available.

    Result: [('dates', 30)]
    Response: We have 30 units of dates available.

    SQL Result: {state["sql_result"]}
    """

    response = llm.invoke(prompt)
    state["final_answer"] = response.content

    return state

# -----------------------
# Routing Function
# -----------------------
def route_intent(state: AppState):
    if state["intent"] == "product":
        return "sql_generator"
    else:
        return "fitness_node"
    

# Build Graph
builder = StateGraph(AppState)

builder.add_node("classify_intent", classify_intent)
builder.add_node("fitness_node", fitness_node)
builder.add_node("sql_generator", sql_generator_node)
builder.add_node("execute_sql", execute_sql_node)
builder.add_node("final_response", final_response_node)

builder.set_entry_point("classify_intent")

builder.add_conditional_edges(
    "classify_intent",
    route_intent,
    {
        "fitness_node": "fitness_node",
        "sql_generator": "sql_generator"
    }
)

builder.add_edge("sql_generator", "execute_sql")
builder.add_edge("execute_sql", "final_response")
builder.add_edge("fitness_node", END)
builder.add_edge("final_response", END)

graph = builder.compile()

# -----------------------
# Run Chat
# -----------------------
while True:
    user_input = input("User: ")

    result = graph.invoke({
        "user_query": user_input,
        "intent": "",
        "sql_query": "",
        "sql_result": "",
        "final_answer": ""
    })

    print("Bot:", result["final_answer"])