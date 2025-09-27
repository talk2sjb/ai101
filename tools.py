from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import Tool
import httpx
from datetime import datetime

def save_to_txt(data: str, filename: str = "research_output.txt"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)
    
    return f"Data successfully saved to {filename}"

save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Saves structured research data to a text file.",
)

def get_tools(http_client: httpx.Client):
    """
    Initializes and returns a list of tools, configured with a shared httpx client
    to handle SSL verification correctly.
    """
    # Configure DuckDuckGo to use the provided httpx client
    search = DuckDuckGoSearchRun(kwargs={"httpx_client": http_client})
    search_tool = Tool(
        name="search",
        func=search.run,
        description="Search the web for information",
    )

    # Configure Wikipedia to use the provided httpx client
    api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=100, wiki_client=http_client)
    wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

    return [search_tool, wiki_tool, save_tool]
