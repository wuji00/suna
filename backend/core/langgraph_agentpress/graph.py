
import os
from langchain_openai import ChatOpenAI
from typing import List, Dict, Any, TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_classic.agents import AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage, HumanMessage
from .supervisor import create_supervisor_agent
from .sub_agents import create_search_agent, create_calculator_agent, calculator

# Make sure to set the API keys in your environment
# os.environ["OPENAI_API_KEY"] = "sk-..."
# os.environ["TAVILY_API_KEY"] = "tvly-..."

# 定义应用状态
class AgentState(TypedDict):
    messages: List[BaseMessage]
    next_node: Optional[str]

# Get the LLM
def get_llm():
    return ChatOpenAI(model="gpt-4o")

# Create the sub-agents
def get_search_agent():
    return create_search_agent(get_llm())

def get_calculator_agent():
    return create_calculator_agent(get_llm())

llm = get_llm()

if __name__ == "__main__":
    search_agent = get_search_agent()
    calculator_agent = get_calculator_agent()

# 定义子代理工具节点
# 这些函数将子代理的调用封装为图中的节点。
def search_agent_node(state: AgentState) -> Dict[str, Any]:
    result = search_agent.invoke(state)
    return {"messages": [HumanMessage(content=result["output"], name="SearchAgent")]}

def calculator_agent_node(state: AgentState) -> Dict[str, Any]:
    result = calculator_agent.invoke(state)
    return {"messages": [HumanMessage(content=result["output"], name="CalculatorAgent")]}

# 定义主管代理节点
# 主管代理决定下一个要调用的节点。
supervisor_tools = [search_agent_node, calculator_agent_node]
supervisor_agent = create_supervisor_agent(llm, [calculator])

def supervisor_node(state: AgentState) -> Dict[str, Any]:
    result = supervisor_agent.invoke(
        {
"input": state["messages"][-1].content,
            "chat_history": state["messages"][:-1],
        }
    )
    # 检查是否有工具调用
    if "tool_calls" in result and result["tool_calls"]:
        tool_call = result["tool_calls"][0]
        tool_name = tool_call['name']
        if tool_name == "search_agent":
            return {"next_node": "search_agent"}
        elif tool_name == "calculator":
            return {"next_node": "calculator_agent"}
    return {"next_node": "end"}  # 如果没有工具调用，则结束

# 创建图
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("search_agent", search_agent_node)
workflow.add_node("calculator_agent", calculator_agent_node)

# 添加边
workflow.add_edge("search_agent", "supervisor")
workflow.add_edge("calculator_agent", "supervisor")

# 定义条件路由
def router(state: AgentState) -> str:
    return state.get("next_node", "end")

workflow.add_conditional_edges(
    "supervisor",
    router,
    {"search_agent": "search_agent", "calculator_agent": "calculator_agent", "end": END},
)

# 设置入口点
workflow.set_entry_point("supervisor")

# 编译图
graph = workflow.compile()

# 打印图的结构
def print_graph():
    try:
        img = graph.get_graph().draw_mermaid_png()
        with open("graph.png", "wb") as f:
            f.write(img)
        print("Graph image saved as graph.png")
    except Exception as e:
        print(f"Error printing graph: {e}")

print_graph()

"""
该文件定义了代理框架的 LangGraph 图。
它包括：
- 状态定义
- 子代理节点
- 主管代理节点
- 节点之间的路由逻辑
"""
