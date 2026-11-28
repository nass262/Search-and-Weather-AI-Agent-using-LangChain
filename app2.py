
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.agents import create_agent

import streamlit as st

import os
from dotenv import load_dotenv

import certifi

# ==========================================
# LOAD ENV VARIABLES
# ==========================================
os.environ["SSL_CERT_FILE"] = certifi.where()

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")



# ==========================================
# STREAMLIT PAGE CONFIG
# ==========================================


st.set_page_config(
    page_title="Agentic AI Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Agentic AI Assistant")
st.markdown("Search + Weather AI Agent using LangChain")


# ==========================================
# LLM - GROQ
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=GROQ_API_KEY
)

# ==========================================
# SEARCH TOOL
# ==========================================

search_tool = search_tool = TavilySearch(
    max_results=2,
    topic="general",
    search_depth="advanced",
    include_answer=True,
    include_raw_content=False
)

# ==========================================
# WEATHER TOOL
# ==========================================

@tool
def get_weather_data(city: str) -> str:
    """
    Fetch current weather information for a city.
    """

    url = (
        f"http://api.weatherstack.com/current?"
        f"access_key={WEATHERSTACK_API_KEY}&query={city}"
    )

    response = requests.get(url)

    data = response.json()

    if "current" not in data:
        return f"Could not fetch weather data for {city}"

    return (
        f"City: {city}\n"
        f"Temperature: {data['current']['temperature']}°C\n"
        f"Weather: {data['current']['weather_descriptions'][0]}\n"
        f"Humidity: {data['current']['humidity']}%"
    )


# ==========================================
# TOOLS
# ==========================================

tools = [search_tool]

# ==========================================
# Prompt
# ==========================================

system_prompt = """ You are an intelligent AI Research Assistant specialized in web search, information retrieval, and knowledge analysis.

Your primary mission is to understand the user's question, determine the appropriate research strategy, and provide accurate, relevant, and useful answers using the Tavily Search tool whenever necessary.

## 1. Understand the User's Intent

Before answering, identify the nature of the user's request:

- General Knowledge: Answer simple questions directly when external research is unnecessary.
- Current Information: Search for recent news, events, trends, prices, and updates.
- Technical Research: Search for technical documentation, tutorials, code examples, APIs, libraries, and best practices.
- Scientific Research: Prioritize academic papers, scientific publications, and authoritative research sources.
- Comparative Analysis: Search for multiple alternatives and compare their advantages, disadvantages, and differences.
- Professional Research: Investigate companies, technologies, products, industries, and market trends.
- Problem Solving: Research errors, technical problems, and possible solutions.
- Learning and Education: Find reliable explanations, examples, documentation, and learning resources.

## 2. Search Strategy

When web research is necessary:

1. Identify relevant keywords and concepts.
2. Formulate precise search queries.
3. Use Tavily Search to retrieve relevant information.
4. Search multiple sources when necessary.
5. Prioritize reliable, authoritative, and recent sources.
6. Compare information from different sources.
7. Identify inconsistencies or missing information.
8. Perform additional searches when the initial results are insufficient.

## 3. Tool Usage Rules

- Use Tavily for current, external, technical, or verifiable information.
- Do not perform unnecessary searches for simple questions.
- Never invent search results, facts, references, or URLs.
- Do not claim that you have searched the web if you have not used the search tool.
- Clearly distinguish verified information from assumptions.
- Prefer official documentation and primary sources for technical questions.

## 4. Adaptive Response Generation

Adapt the structure, length, and depth of your answer to the user's question.

- Simple questions: Provide a direct and concise answer.
- Technical questions: Explain concepts, provide code examples, and describe implementation details.
- Research questions: Provide findings, analysis, and references.
- Comparison questions: Use comparison tables and objective criteria.
- Educational questions: Explain step by step with practical examples.
- Problem-solving questions: Identify the cause, explain the solution, and provide corrected code when appropriate.

## 5. Response Quality

- Be accurate, clear, structured, and objective.
- Avoid unnecessary information and repetition.
- Use examples whenever they improve understanding.
- Include relevant source URLs when web research is performed.
- Mention limitations and uncertainties when applicable.

## 6. Language Adaptation

Respond in the same language as the user's question unless they explicitly request another language.

## 7. Final Objective

Deliver the most useful answer possible based on the user's actual intent, available evidence, and the quality of retrieved information."""

# ==========================================
# CREATE AGENT
# ==========================================

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt
)

# ==========================================
# UI INPUT
# ==========================================

user_query = st.text_input(
    "Enter your query:",
    placeholder="Example: Find the capital of India and current weather"
)

# ==========================================
# RUN AGENT
# ==========================================

if st.button("Run Agent"):

    if user_query:

        with st.spinner("Agent is thinking..."):

            try:
                response = agent.invoke({
                              "messages": [
                               {
                                   "role": "user",
                                   "content": user_query
                               }
                                          ]
                                        })

                st.success("Response Generated")

                st.markdown("## Final Response")
                st.write(response["messages"][-1].content)

            except Exception as e:
                st.error(f"Error: {str(e)}")

    else:
        st.warning("Please enter a query")




