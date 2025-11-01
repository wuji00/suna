
# Supervisor Agent
from langchain_openai import ChatOpenAI
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents import create_openai_functions_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool
from typing import List, Dict, Any

# 定义主管代理的提示
# 定义主管代理的提示
prompt_template = """
你是一个多智能体系统的主管。你的任务是根据用户的请求，将任务分配给合适的子智能体。
子智能体包括：
- `search_agent`: 用于执行网络搜索，回答关于时事、天气等问题。
- `calculator_agent`: 用于执行数学计算。

根据用户的输入，决定将任务分配给哪个智能体。如果用户只是打招呼或进行一般性对话，请直接回复。

当前的对话历史:
{chat_history}

用户输入: {input}

你的回应应该是要调用的子智能体的名称（例如 `search_agent` 或 `calculator_agent`），或者直接给用户的回复。
"""

# 创建主管代理
def create_supervisor_agent(llm, tools: List[Any]) -> AgentExecutor:
    tools.append(TavilySearchResults(max_results=2))
    """
    创建一个主管代理，负责将任务分配给不同的子代理。

    :param llm: 语言模型实例
    :param tools: 子代理工具列表
    :return: 主管代理执行器
    """
    # 定义提示模板
    # 这部分代码定义了代理与语言模型交互时使用的提示模板。
    # `MessagesPlaceholder` 用于在提示中插入多轮对话历史，这对于保持上下文非常重要。
    # `ChatPromptTemplate.from_messages` 用于创建一个结构化的提示，包含系统消息、对话历史和用户输入。
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", prompt_template),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )
    # 创建主管代理
    # `create_openai_functions_agent` 是一个函数，它利用 OpenAI 模型的函数调用能力来创建一个代理。
    # 这个代理可以根据提示和可用工具，智能地决定下一步应该执行哪个动作（例如，调用某个工具或直接回复）。
    supervisor_agent = create_openai_functions_agent(llm, tools, prompt)

    # 创建并返回代理执行器
    # `AgentExecutor` 负责实际执行代理的决策。它接收代理和工具，并处理整个执行流程，
    # 包括调用语言模型获取决策、执行工具、处理工具输出，并循环这个过程直到任务完成。
    # `handle_parsing_errors=True` 参数表示执行器会优雅地处理任何解析错误，增强了代理的鲁棒性。
    return AgentExecutor(
        agent=supervisor_agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
    )
"""
该文件定义了主管代理，它将根据用户的输入决定将任务路由到哪个子代理。
"""
