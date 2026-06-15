from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages


load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile")


class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    messages = state['messages']
    response = llm.invoke(messages)
    return {'messages': [response]}


checkpoint = MemorySaver()


graph = StateGraph(ChatState)
# Add nodes
graph.add_node('chat_node', chat_node)
# Add edges
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)


chatbot = graph.compile(checkpointer=checkpoint)


# initial_state = {
#     'messages': [HumanMessage(content='What is Object oriented programming?')]
# }
# response = chatbot.invoke(initial_state)
# response['messages'][-1].content


# while True:
#     user_message = input('Type here: ')
#     print('User:', user_message)
#     if user_message.strip().lower() in ['exit', 'quit', 'bye']:
#         break
#     config = {'configurable': {'thread_id': thread_id}}
#     response = chatbot.invoke({'messages': [HumanMessage(content=user_message)]},  config=config)
#     print('AI:', response['messages'][-1].content)