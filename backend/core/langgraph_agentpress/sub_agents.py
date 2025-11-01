
# Sub Agents
from langchain_openai import ChatOpenAI
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents import create_openai_functions_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool
from typing import Any, List
# 创建搜索代理
def create_search_agent(llm: ChatOpenAI) -> AgentExecutor:
    """
    创建一个专门用于网络搜索的代理。

    :param llm: 语言模型实例
    :return: 搜索代理执行器
    """
    # 定义搜索工具
    # `TavilySearchResults` 是一个预构建的工具，用于执行网络搜索。
    # `max_results=2` 参数限制了搜索结果的数量，有助于减少信息过载并提高效率。
    search_tool = TavilySearchResults(max_results=2)
    tools = [search_tool]

    # 定义搜索代理的提示
    # 这个提示指导代理如何使用搜索工具来回答问题。
    # 它明确了代理的角色、可用工具以及与用户的互动方式。
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "你是一个专门进行网络搜索的助手。"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    # 创建并返回搜索代理
    # `create_openai_functions_agent` 用于创建一个能够利用 OpenAI 函数调用能力的代理。
    # 这个代理可以智能地决定是直接回答还是使用搜索工具来查找信息。
    agent = create_openai_functions_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)

# 创建计算器代理
@tool
def calculator(first_number: int, second_number: int) -> int:
    """一个可以做加法的计算器"""
    return first_number + second_number

def create_calculator_agent(llm: ChatOpenAI) -> AgentExecutor:
    """
    创建一个专门用于数学计算的代理。

    :param llm: 语言模型实例
    :return: 计算器代理执行器
    """
    tools: List[Any] = [calculator]

    # 定义计算器代理的提示
    # 这个提示告诉代理它的主要任务是执行计算。
    # 明确的指示有助于代理更准确地理解和响应用户的计算请求。
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "你是一个专门进行数学计算的助手。"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    # 创建并返回计算器代理
    # 与搜索代理类似，这里也使用 `create_openai_functions_agent` 来创建一个能够处理计算任务的代理。
    # `AgentExecutor` 负责执行代理的决策，调用计算器工具并返回结果。
    agent = create_openai_functions_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)
"""
该文件定义了两个子代理：
- `search_agent`：用于执行网络搜索。
- `calculator_agent`：用于执行数学计算。
"""
