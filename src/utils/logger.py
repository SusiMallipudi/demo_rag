import logging
import streamlit as st
from langchain_core.callbacks import BaseCallbackHandler
from typing import Any, Dict, List, Union

class StreamlitLogHandler(BaseCallbackHandler):
    def __init__(self, container):
        self.container = container
        self.text = ""

    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> None:
        self.text += f"**LLM Start**: Processing request...\n\n"
        self.container.markdown(self.text)

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.text += f"**LLM End**: Response generated.\n\n"
        self.container.markdown(self.text)

    def on_chain_start(
        self, serialized: Dict[str, Any], inputs: Dict[str, Any], **kwargs: Any
    ) -> None:
        class_name = serialized.get("name", "Chain")
        self.text += f"**Chain Start**: Entering {class_name}\n\n"
        self.container.markdown(self.text)

    def on_chain_end(self, outputs: Dict[str, Any], **kwargs: Any) -> None:
        self.text += f"**Chain End**: Finished chain execution.\n\n"
        self.container.markdown(self.text)

    def on_tool_start(
        self, serialized: Dict[str, Any], input_str: str, **kwargs: Any
    ) -> None:
        self.text += f"**Tool Start**: Calling {serialized.get('name')} with input: `{input_str}`\n\n"
        self.container.markdown(self.text)

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        self.text += f"**Tool End**: Tool finished.\n\n"
        self.container.markdown(self.text)

    def on_text(self, text: str, **kwargs: Any) -> None:
        self.text += f"{text}\n"
        self.container.markdown(self.text)

def setup_logger():
    # Configure standard python logging to also go to stdout/stderr if needed
    logging.basicConfig(level=logging.INFO)
