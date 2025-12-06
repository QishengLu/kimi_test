import json
import os
import sys
from typing import List, Dict, Any
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# Add src to path to import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import tools and prompt from existing modules
from mcp_server import TOOLS, execute_tool
from prompt.system_prompt import get_system_prompt


class RCAAgent:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.messages: List[Dict[str, Any]] = []

    def call_llm_api(self) -> str:
        """
        Call OpenRouter API with Kimi K2 model for deep research with tool calling.
        Uses agentic loop to handle multiple tool calls.
        """
        print("\n[System] Calling OpenRouter API (Kimi K2)...")
        
        # Use OpenRouter API Key
        api_key = os.getenv("OPENROUTER_API_KEY")
        model = os.getenv("KIMI_MODEL", "moonshotai/kimi-k2")
        
        if not api_key:
            raise ValueError("Please set OPENROUTER_API_KEY in .env")
            
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=600
        )
        
        max_iterations = 50  # Kimi can handle many iterations
        iteration = 0
        
        while iteration < max_iterations:
            iteration += 1
            print(f"\n[System] Iteration {iteration}...")
            
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=self.messages,
                    tools=TOOLS,
                    tool_choice="auto",
                    max_tokens=16384,
                    extra_headers={
                        "HTTP-Referer": "https://github.com/rca-agent",
                        "X-Title": "RCA Agent"
                    }
                )
                
                assistant_message = response.choices[0].message
                
                # Add assistant message to history
                msg_dict = {"role": "assistant", "content": assistant_message.content or ""}
                if assistant_message.tool_calls:
                    msg_dict["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        }
                        for tc in assistant_message.tool_calls
                    ]
                self.messages.append(msg_dict)
                
                # Check if there are tool calls
                if assistant_message.tool_calls:
                    print(f"[System] Model requested {len(assistant_message.tool_calls)} tool call(s)")
                    
                    for tool_call in assistant_message.tool_calls:
                        tool_name = tool_call.function.name
                        try:
                            tool_args = json.loads(tool_call.function.arguments)
                        except json.JSONDecodeError:
                            tool_args = {}
                        
                        # Execute the tool (imported from mcp_server)
                        tool_result = execute_tool(tool_name, tool_args)
                        print(f"[Agent] Tool {tool_name} result length: {len(tool_result)} chars")
                        
                        # Add tool result to messages
                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": tool_result
                        })
                else:
                    # No tool calls, we have the final response
                    print("[System] No more tool calls, returning final response")
                    return assistant_message.content or ""
                    
            except Exception as e:
                print(f"[Error] API call failed: {e}")
                raise Exception(f"API Call failed: {e}")
        
        # If we hit max iterations, return the last content
        print(f"[Warning] Reached max iterations ({max_iterations})")
        return self.messages[-1].get("content", "Max iterations reached without final response.")

    def save_history(self, output_path: str = None):
        """Save the conversation history to a JSON file."""
        if output_path is None:
            output_path = os.getenv("OUTPUT_PATH", "experiments/kimi/output.json")
            
        try:
            # Ensure directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(self.messages, f, ensure_ascii=False, indent=2)
            print(f"\n[System] History saved to {output_path}")
        except Exception as e:
            print(f"\n[System] Error saving history: {e}")

    def run(self):
        print("Starting RCA Agent with Kimi K2 (OpenRouter)...")
        print("Using local tool execution for parquet data analysis.")
        
        # Get system prompt from yaml file
        system_prompt = get_system_prompt()
        
        # Initialize messages with system and user prompt
        self.messages = [
            {"role": "system", "content": "You are an expert Root Cause Analysis (RCA) agent. You analyze data systematically using available tools to identify root causes of issues. Think step by step and use tools iteratively to explore and understand the data before drawing conclusions."},
            {"role": "user", "content": system_prompt}
        ]
        
        try:
            # Call Kimi K2 with agentic loop
            response = self.call_llm_api()
            
            print("\n" + "="*80)
            print("Analysis Complete.")
            print("="*80)
            print(response)
            
        except Exception as e:
            print(f"Error: {e}")
        
        # Save history at the end of the run
        self.save_history()

if __name__ == "__main__":
    agent = RCAAgent()
    agent.run()
