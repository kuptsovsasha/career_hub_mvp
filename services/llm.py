from openai import OpenAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from typing import Dict, List, Optional, Any, Type
from pydantic import BaseModel
import logging
from config import OPENAI_API_KEY, OPENAI_MODEL, OPENAI_EMBEDDING_MODEL, MAX_TOKENS, TEMPERATURE

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize OpenAI client
client = OpenAI(api_key=OPENAI_API_KEY)

# Initialize LangChain components
llm = ChatOpenAI(
    api_key=OPENAI_API_KEY,
    model=OPENAI_MODEL,
    temperature=TEMPERATURE,
    max_tokens=MAX_TOKENS
)

embeddings = OpenAIEmbeddings(
    api_key=OPENAI_API_KEY,
    model=OPENAI_EMBEDDING_MODEL
)

def ask_llm(prompt: str, system_prompt: str = "You are a helpful AI career assistant.") -> str:
    """
    Send a prompt to OpenAI GPT model and return the response.
    Uses the new OpenAI client API.
    """
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Error communicating with LLM: {str(e)}")
        return f"Error communicating with LLM: {str(e)}"

def ask_llm_structured(
    prompt_template: str,
    variables: Dict[str, Any],
    system_prompt: str = "You are a helpful AI career assistant.",
    output_model: Optional[Type[BaseModel]] = None
) -> Any:
    """
    Use LangChain for structured prompts with templates.
    If 'output_model' is provided, attempts to parse the response into a Pydantic object.
    """
    try:
        # If no output model is specified, proceed as before (text -> text)
        if not output_model:
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", prompt_template)
            ])
            chain = prompt | llm
            response = chain.invoke(variables)
            return response.content

        # If output model is specified, use PydanticOutputParser
        else:
            # 1. Create a parser based on your Pydantic model
            parser = PydanticOutputParser(pydantic_object=output_model)

            # 2. Add formatting instructions to the prompt
            # This helps the model understand the JSON format to return the response
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{prompt}\n\n{format_instructions}")
            ])

            # 3. Create a chain: prompt -> model -> parser
            chain = prompt | llm | parser

            # 4. Invoke the chain
            response = chain.invoke({
                "prompt": prompt_template.format(**variables),
                "format_instructions": parser.get_format_instructions()
            })

            # Return the resulting Pydantic object
            return response

    except Exception as e:
        logger.error(f"Error with structured LLM call: {str(e)}")
        # Can return the error or the exception object itself for further processing
        raise e


def generate_embeddings(text: str) -> List[float]:
    """
    Generate embeddings for text using OpenAI embeddings.
    """
    try:
        return embeddings.embed_query(text)
    except Exception as e:
        logger.error(f"Error generating embeddings: {str(e)}")
        return []

def generate_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for multiple texts.
    """
    try:
        return embeddings.embed_documents(texts)
    except Exception as e:
        logger.error(f"Error generating batch embeddings: {str(e)}")
        return []
