import json
from tools import list_tables_in_directory, get_schema, query_parquet_files


# ============================================================================
# Tool Definitions for OpenAI-compatible API (used by rca_agent.py)
# ============================================================================
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_parquet_tables",
            "description": "List all parquet files in the specified directory with metadata including filename, path, row count, and column count. Call this first to discover available data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "The directory path to scan for parquet files. Default is 'data'."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_parquet_schema",
            "description": "Get the schema (column names and types) of a parquet file. Returns column information and row count.",
            "parameters": {
                "type": "object",
                "properties": {
                    "parquet_file": {
                        "type": "string",
                        "description": "Path to the parquet file (e.g., 'data/logs.parquet')."
                    }
                },
                "required": ["parquet_file"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_parquet",
            "description": "Execute SQL queries on parquet files using DuckDB. The parquet files are registered as views using their base filename (without extension). Use this to analyze data with SQL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "parquet_files": {
                        "type": "string",
                        "description": "Path to the parquet file(s) to query. Can be a single path or comma-separated paths (e.g., 'data/logs.parquet' or 'data/logs.parquet,data/traces.parquet')."
                    },
                    "query": {
                        "type": "string",
                        "description": "SQL query to execute. Use the filename (without .parquet extension) as the table name. Example: 'SELECT * FROM logs LIMIT 10'"
                    }
                },
                "required": ["parquet_files", "query"]
            }
        }
    }
]


# ============================================================================
# Tool Execution Function (used by rca_agent.py)
# ============================================================================
def execute_tool(tool_name: str, tool_args: dict) -> str:
    """Execute a tool call locally and return the result as a string."""
    try:
        print(f"[Tool] Executing: {tool_name} with args: {tool_args}")
        
        if tool_name == "list_parquet_tables":
            directory = tool_args.get("directory", "data")
            # Call the underlying function from tools.py directly
            return list_tables_in_directory(directory)
        
        elif tool_name == "get_parquet_schema":
            parquet_file = tool_args.get("parquet_file")
            if not parquet_file:
                return json.dumps({"error": "parquet_file parameter is required"})
            # Call the underlying function from tools.py directly
            return get_schema(parquet_file)
        
        elif tool_name == "query_parquet":
            parquet_files = tool_args.get("parquet_files")
            query = tool_args.get("query")
            if not parquet_files or not query:
                return json.dumps({"error": "parquet_files and query parameters are required"})
            # Handle comma-separated files
            if "," in parquet_files:
                files_list = [f.strip() for f in parquet_files.split(",")]
            else:
                files_list = parquet_files
            # Call the underlying function from tools.py directly
            return query_parquet_files(files_list, query)
        
        else:
            return json.dumps({"error": f"Unknown tool: {tool_name}"})
            
    except Exception as e:
        return json.dumps({"error": f"Tool execution failed: {str(e)}"})
