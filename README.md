# LangGraph Fitness & Inventory Assistant

This project is a simple AI assistant built using **LangGraph**, **LangChain**, and **SQLite**.  
The assistant can answer fitness/diet questions and check product availability from an inventory database.

This project demonstrates:
- LangGraph workflow
- LLM intent classification
- SQL query generation using LLM
- Tool usage (SQLite database)
- Conditional routing in LangGraph
- Multi-node AI workflow

---

## Features

The assistant can handle two types of queries:

### 1. Fitness / Diet Questions
Examples:
- How much protein should I eat?
- Suggest a diet for weight loss
- What are good sources of protein?

The LLM answers these directly.

### 2. Product / Inventory Queries
Examples:
- Do you have milk?
- How many dates do you have?
- I want to buy apples

The system:
1. Detects product intent
2. Generates SQL query using LLM
3. Queries SQLite database
4. Returns product availability

If product not available: Sorry, we don't have this product. We will refill it soon.

### To run the application
python main.py