# imports
from datetime import date
import json
from groq import Groq
from tavily import TavilyClient
import os

# globals
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# tool implementations
tools = [
      {
          "type": "function",
          "function": {
              "name": "search_web",
              "description": "Search the web for information",
              "parameters": {
                  "type": "object",
                  "properties": {
                      "query": {
                          "type": "string",
                          "description": "The query to search the web for"
                      }
                  }
              }
          },
          "required": ["query"]
      },
      {
          "type": "function",
          "function": {
              "name": "perform_financial_analysis",
              "description": "Perform financial analysis based on the data provided",
              "parameters": {
                  "type": "object",
                  "properties": {
                      "data": {
                          "type": "string",
                          "description": "The data to perform financial analysis on"
                      }
                  }
              }
          },
          "required": ["data"]
      }
  ]



def search_web(query):
  result = tavily_client.search(query=query) # because you don't necessarily know what param you're passing
  return result


def perform_financial_analysis(data):
    """
    Perform financial analysis based on the data provided.
    """
    system_prompt = "You are a financial analyst. You are given data and you need to perform financial analysis on it. You NEVER make up any information. You ONLY use the data provided to you. You provide comprehensive financial analysis and insights. You are verbose and not concise."
    
    user_prompt = f"Analyze this data and provide financial insights:\n\n{data}"

    prompt = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=prompt,
        temperature=0,
        max_completion_tokens=8192,
        top_p=1,
        include_reasoning=False
    )

    return response.choices[0].message.content

available_tools = {
    "search_web": search_web,
    "perform_financial_analysis": perform_financial_analysis
}

# helper
def call_llm(messages):
  chat_completion = groq_client.chat.completions.create(
    messages=messages,
    model="qwen/qwen3-32b",
    tools=tools
  )
  return (chat_completion.choices[0].message.content, chat_completion.choices[0].message.tool_calls)



# bot routine
def bot(user_query):
  messages = []
  messages.append({"role": "system", "content": f"Today is {date.today()}. You are a financial assistant. Use the search_web and perform_financial_analysis functions to perform financial analysis and provide the results. For any analysis, make sure to call the perform_financial_analysis tool, do not skip it if the intent in the user query is to do any analysis."})
  messages.append({"role": "user", "content": user_query})
  
  response, tool_calls = call_llm(messages=messages)
  if tool_calls:
    messages.append({"role": "assistant", "content": response or ""})
    
  while tool_calls:
    for tool_call in tool_calls:
      tool_name = tool_call.function.name
      tool_args = json.loads(tool_call.function.arguments)
      
      # result = tool_name(**tool_args)
      result = available_tools[tool_name](**tool_args)
      messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(result)})
    
    response, tool_calls = call_llm(messages=messages)
    if tool_calls:
      messages.append({"role": "assistant", "content": response or ""})
    else:
      final_response = response or "no response returned"
      
  return final_response
    
if __name__ == "__main__":
  response = bot("What is the highest grossing movie this week")
  print(response)
  