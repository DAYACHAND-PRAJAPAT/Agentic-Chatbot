from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
import sqlite3
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
import requests
import math


load_dotenv()


llm = ChatGroq(model="llama-3.3-70b-versatile")




search_tool = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced"
)


@tool
def calculator(expression: str) -> str:
    """
    Useful for simple math calculations.
    Input should be a valid math expression.
    Example: 2 + 2, math.sqrt(16), 10 * 5
    """

    try:
        allowed = {
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum
        }

        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)
    
    except Exception as e:
        return f"Calculation error: {str(e)}"
    


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha vantage with API key in the URL.
    """

    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=X429ZG3DSRUKUCDJ"
    r = requests.get(url)
    return r.json()


@tool
def get_weather(location: str) -> dict:
    """
    Fetch real-time weather for a given location.
    Example: Jaipur, London, New York
    """

    try:
        # Step 1: Convert location to latitude & longitude
        geo_url = (
            f"https://geocoding-api.open-meteo.com/v1/search"
            f"?name={location}&count=1&language=en&format=json"
        )

        geo_response = requests.get(geo_url).json()

        if "results" not in geo_response:
            return {"error": f"Location '{location}' not found"}

        lat = geo_response["results"][0]["latitude"]
        lon = geo_response["results"][0]["longitude"]

        # Step 2: Fetch current weather
        weather_url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&current_weather=true"
        )

        weather_response = requests.get(weather_url).json()

        current = weather_response["current_weather"]

        return {
            "location": location,
            "temperature_c": current["temperature"],
            "wind_speed_kmh": current["windspeed"],
            "wind_direction": current["winddirection"],
            "weather_code": current["weathercode"],
            "time": current["time"]
        }

    except Exception as e:
        return {"error": str(e)}



tools = [ search_tool, calculator, get_stock_price, get_weather]

llm_with_tools = llm.bind_tools(tools)



class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)


conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpoint = SqliteSaver(conn)


graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpoint)




def get_all_threads():
    all_threads = set()
    for checkp in checkpoint.list(None):
        all_threads.add(checkp.config['configurable']['thread_id'])

    return list(all_threads)

