from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from langchain_community.tools.tavily_search import TavilySearchResults
import os
from langchain.agents import create_agent

from langchain_groq import ChatGroq

groq_api_key='INSERT_YOUR_API_KEY'
os.environ["TAVILY_API_KEY"]='INSERT_YOUR_API_KEY'

MODEL_NAMES=[
    "llama-3.1-8b-instant",  # Model 1: Llama 3 with specific configuration
    "mixtral-8x7b-32768"
]

tool_tavily=TavilySearchResults(max_results=2)

tools=[tool_tavily,]

app=FastAPI(title='Langgraph AI Agent')

class RequestState(BaseModel):
    model_name:str
    system_prompt:str
    messages:List[str]


@app.post("/chat")
def chat_endpoint(request:RequestState):

    if request.model_name not in MODEL_NAMES:
        return {"error":"Invalid model name.Please select a valid model"}
    
    llm=ChatGroq(groq_api_key=groq_api_key,model_name=request.model_name)

    agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=request.system_prompt,
    )



    state={"messages":request.messages}

    result=agent.invoke(state)

    return result

# Run the application if executed as the main script
if __name__ == '__main__':
    import uvicorn  # Import Uvicorn server for running the FastAPI app
    uvicorn.run(app, host='127.0.0.1', port=8000)  # Start
