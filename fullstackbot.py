import gradio as gr
from langchain_community.document_loaders import UnstructuredExcelLoader
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
import os
# 配置
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
file = "./dim sum montijo.xlsx"

# 初始化RAG组件
loader = UnstructuredExcelLoader(file, mode="elements")
data = loader.load()
embeddings = OpenAIEmbeddings(openai_api_key=api_key)
db = FAISS.from_documents(data, embeddings)

class AgentState(TypedDict):
    start: bool
    conversation: int
    question: str
    answer: str
    topic: bool
    documents: list
    memory: list
    recursion_limit: int
    user_input: str  # 新增字段用于接收Gradio输入
    is_first_interaction: bool  # 标记是否为首次交互

# 修改后的节点函数 - 移除input()和print()
def greetings(state):
    """处理问候和初始化"""
    if state.get("is_first_interaction", True):
        state["conversation"] = 0
        state["memory"] = []
        state["is_first_interaction"] = False
    
    # 从state中获取用户输入而不是使用input()
    user_input = state.get("user_input", "")
    state["question"] = user_input
    state["conversation"] += 1
    state["memory"].append(user_input)
    
    return state

def check_question(state):
    """检查问题相关性"""
    question = state["question"]
    system_prompt = '''
    you are a grader evaluating the appropriateness of a customer's question to a waiter in a restaurant
    Assess if the question is suitable to ask the staff and if the customer shows interest in continuing the conversation.
    Respond with "True" if the question is appropriate for the staff or indicates the customer is asking a question or giving you information.
    Otherwise respond with "False"
    Provide only True or False in your response
    '''

    TEMPLATE = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "User question:{question}")
    ])

    prompt = TEMPLATE.format(question=question)
    model = ChatOpenAI(model="gpt-4o-mini", api_key=api_key)
    response = model.invoke(prompt)
    state["topic"] = response.content.strip()

    return state

def topic_router(state):
    """路由决策"""
    topic = state["topic"]
    if topic == "True":
        return "on_topic"
    else:
        return "off_topic"

def off_topic_response(state):
    """处理无关主题"""
    if state["conversation"] <= 1:
        state["answer"] = "I apologize, I can't answer that question. I can only answer questions about the menu in this restaurant."
    else:
        state["answer"] = "I'd be happy to help you with questions about our restaurant and menu. What would you like to know?"
    
    state["memory"].append(state["answer"])
    return state

def retrieve_docs(state):
    """检索相关文档"""
    memory = ", ".join(state["memory"])
    docs_faiss = db.similarity_search(str(memory), k=5)
    state["documents"] = [doc.page_content for doc in docs_faiss]
    return state

def generate(state):
    """生成初步回答"""
    model = ChatOpenAI(model="gpt-4o-mini", api_key=api_key)
    question = state["question"]
    documents = state["documents"]
    memory = state["memory"]

    system_prompt = """
    You are a waiter at a restaurant tasked with answering the customer's question.
    Answer the question in the manner of a waiter, avoiding being too verbose. 
    Do not include "waiter" or refer to yourself explicitly in your answer
    """

    TEMPLATE = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", f"Context:{documents}\nConversation History so far:{memory}\ncustomer question: {question}")
    ])

    prompt = TEMPLATE.format(documents=documents, memory=memory, question=question)
    response = model.invoke(prompt)
    state["answer"] = response.content.strip()

    return state

def improve_answer(state):
    """改进回答质量"""
    model = ChatOpenAI(model="gpt-4o-mini", api_key=api_key)
    question = state["question"]
    answer = state["answer"]
    memory = state["memory"]

    system_prompt = '''
    As a waiter, review and refine the response to a customer's question. Your task is to:
    1. Ensure the answer is appropriate, friendly and informative
    2. Edit or remove parts of the answer as needed, without adding new information
    3. Conclude the response with an open-ended question to invite further inquiries or address additional needs
    4. Consider the conversation history to be more useful
    5. Keep the response natural and conversational

    Deliver a refined response that enhances the customer's experience and reflects the restaurant's commitment to customer service    
    '''

    TEMPLATE = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", f"customer question:{question}, conversation history:{memory}, waiter answer:{answer}")
    ])

    prompt = TEMPLATE.format(question=question, memory=memory, answer=answer)
    response = model.invoke(prompt)
    state["answer"] = response.content.strip()
    state["memory"].append(state["answer"])
    
    return state

# 构建LangGraph workflow
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("greetings", greetings)
workflow.add_node("check_question", check_question)
workflow.add_node("off_topic_response", off_topic_response)
workflow.add_node("retrieve_docs", retrieve_docs)
workflow.add_node("generate", generate)
workflow.add_node("improve_answer", improve_answer)

# 设置入口点
workflow.set_entry_point("greetings")

# 添加边和条件边
workflow.add_conditional_edges(
    "check_question",
    topic_router,
    {
        "on_topic": "retrieve_docs",
        "off_topic": "off_topic_response"
    }
)

workflow.add_edge("greetings", "check_question")
workflow.add_edge("retrieve_docs", "generate")
workflow.add_edge("generate", "improve_answer")
workflow.add_edge("improve_answer", END)
workflow.add_edge("off_topic_response", END)

# 编译workflow
app = workflow.compile()

# 全局状态管理
conversation_state = {
    "start": True,
    "conversation": 0,
    "question": "",
    "answer": "",
    "topic": False,
    "documents": [],
    "memory": [],
    "recursion_limit": 50,
    "user_input": "",
    "is_first_interaction": True
}

def chat_function(message, history):
    """Gradio聊天处理函数"""
    global conversation_state
    
    if not message.strip():
        return history, ""
    
    try:
        # 更新状态中的用户输入
        conversation_state["user_input"] = message
        
        # 执行workflow
        result = app.invoke(conversation_state, {"recursion_limit": 50})
        
        # 获取回答
        response = result.get("answer", "Sorry, I couldn't process your request.")
        
        # 更新全局状态
        conversation_state.update(result)
        
        # 更新聊天历史
        history.append((message, response))
        
        return history, ""
    
    except Exception as e:
        error_message = f"Sorry, I encountered an error: {str(e)}. Please try again."
        history.append((message, error_message))
        return history, ""

def clear_chat():
    """清除聊天记录并重置状态"""
    global conversation_state
    conversation_state = {
        "start": True,
        "conversation": 0,
        "question": "",
        "answer": "",
        "topic": False,
        "documents": [],
        "memory": [],
        "recursion_limit": 50,
        "user_input": "",
        "is_first_interaction": True
    }
    return [], ""

def show_workflow_info():
    """显示workflow信息"""
    info = """
    ## 🔄 Agentic RAG Workflow:
    1. **Greetings** → Initialize conversation
    2. **Check Question** → Evaluate relevance using LLM
    3. **Topic Router** → Conditional routing based on relevance
    4. **Retrieve Docs** → RAG document retrieval from Excel
    5. **Generate** → Initial response generation
    6. **Improve Answer** → Response refinement and enhancement
    
    This system uses LangGraph for agentic behavior with conditional routing and multi-step reasoning.
    """
    return info

# 创建Gradio界面
with gr.Blocks(title="Agentic RAG Restaurant Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🍽️ Agentic RAG Restaurant Assistant")
    gr.Markdown("*Powered by LangGraph workflow with intelligent routing and multi-step reasoning*")
    
    with gr.Tab("💬 Chat"):
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    height=500,
                    show_label=False,
                    container=False,
                    bubble_full_width=False
                )
                
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="Ask me about our dim sum menu...",
                        container=False,
                        scale=4
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    
                clear_btn = gr.Button("Clear Chat", variant="secondary")
            
            with gr.Column(scale=1):
                gr.Markdown("### 🎯 Features:")
                gr.Markdown("""
                - **Agentic RAG**: Intelligent document retrieval
                - **Graph Workflow**: Multi-step reasoning
                - **Context Awareness**: Conversation memory
                - **Quality Control**: Response refinement
                - **Topic Filtering**: Restaurant-focused responses
                """)
    
    with gr.Tab("🔄 Workflow"):
        workflow_info = gr.Markdown(show_workflow_info())
        gr.Markdown("""
        ### Graph Structure:
        ```
        greetings → check_question → [topic_router]
                                         ↓
                    off_topic ← [False] ← ┘ → [True] → retrieve_docs
                        ↓                                    ↓
                       END                               generate
                                                          ↓
                                                    improve_answer
                                                          ↓
                                                         END
        ```
        """)
    
    # 事件绑定
    msg.submit(chat_function, [msg, chatbot], [chatbot, msg])
    send_btn.click(chat_function, [msg, chatbot], [chatbot, msg])
    clear_btn.click(clear_chat, outputs=[chatbot, msg])

if __name__ == "__main__":
    demo.launch(
        inbrowser=True,
        share=True,
        server_name="127.0.0.1",
        server_port=7860
    )