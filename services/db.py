import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Optional, Any
import logging
import uuid
from datetime import datetime
from config import CHROMADB_PATH, OPENAI_API_KEY
from services.llm import generate_embeddings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize ChromaDB client
client = chromadb.PersistentClient(path=CHROMADB_PATH)

# Initialize OpenAI embedding function for ChromaDB
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=OPENAI_API_KEY,
    model_name="text-embedding-3-small"
)

# Create or get collections with embedding function
career_collection = client.get_or_create_collection(
    name="career_context",
    embedding_function=openai_ef,
    metadata={"description": "Career advice and context storage"}
)

interview_collection = client.get_or_create_collection(
    name="interview_answers",
    embedding_function=openai_ef,
    metadata={"description": "Interview questions and answers"}
)

cv_collection = client.get_or_create_collection(
    name="cv_templates",
    embedding_function=openai_ef,
    metadata={"description": "CV templates and examples"}
)

def get_relevant_context(
    job_title: str, 
    skills: List[str], 
    job_history: List[str],
    certifications: List[str],
    n_results: int = 5
) -> List[Dict[str, Any]]:
    """
    Retrieve relevant context from ChromaDB based on job data using vector similarity.
    """
    try:
        # Create a comprehensive query
        query_text = f"Job Title: {job_title}\nSkills: {', '.join(skills)}\nExperience: {', '.join(job_history)}\nCertifications: {', '.join(certifications)}"
        print("Query Text:", query_text)
        # Query the collection
        results = career_collection.query(
            query_texts=[query_text],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        contexts = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                context = {
                    "content": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "relevance_score": 1 - results['distances'][0][i] if results['distances'] else 0
                }
                contexts.append(context)
        
        logger.info(f"Retrieved {len(contexts)} relevant contexts for job title: {job_title}")
        return contexts
        
    except Exception as e:
        logger.error(f"Error retrieving context: {str(e)}")
        return []

def store_career_context(
    job_title: str, 
    skills: List[str], 
    job_history: List[str],
    certifications: List[str],
    advice: str,
    additional_metadata: Optional[Dict] = None
) -> bool:
    """
    Store generated career advice in ChromaDB with proper embeddings.
    """
    try:
        # Create document text
        document = f"""
            Job Title: {job_title}
            Skills: {', '.join(skills)}
            Job History: {', '.join(job_history)}
            Certifications: {', '.join(certifications)}
            Career Advice: {advice}
        """
        
        # Create metadata
        metadata = {
            "job_title": job_title,
            "skills": ", ".join(skills),
            "job_history": ", ".join(job_history),
            "certifications": ", ".join(certifications),
            "timestamp": datetime.now().isoformat(),
            "type": "career_advice"
        }
        
        if additional_metadata:
            metadata.update(additional_metadata)
        
        # Generate unique ID
        doc_id = str(uuid.uuid4())
        
        # Add to collection
        career_collection.add(
            documents=[document],
            metadatas=[metadata],
            ids=[doc_id]
        )
        
        logger.info(f"Stored career advice for job title: {job_title}")
        return True
        
    except Exception as e:
        logger.error(f"Error storing career context: {str(e)}")
        return False

def store_interview_answer(
    question: str, 
    answer: str,
    job_title: Optional[str] = None,
    feedback: Optional[str] = None
) -> bool:
    """
    Store interview answers in ChromaDB with embeddings.
    """
    try:
        # Create document
        document = f"Question: {question}\nAnswer: {answer}"
        if feedback:
            document += f"\nFeedback: {feedback}"
        
        # Create metadata
        metadata = {
            "question": question,
            "timestamp": datetime.now().isoformat(),
            "type": "interview_qa"
        }
        
        if job_title:
            metadata["job_title"] = job_title
        
        # Generate unique ID
        doc_id = str(uuid.uuid4())
        
        # Add to collection
        interview_collection.add(
            documents=[document],
            metadatas=[metadata],
            ids=[doc_id]
        )
        
        logger.info(f"Stored interview answer for question: {question[:50]}...")
        return True
        
    except Exception as e:
        logger.error(f"Error storing interview answer: {str(e)}")
        return False

def get_similar_interview_qa(
    question: str,
    job_title: Optional[str] = None,
    n_results: int = 3
) -> List[Dict[str, Any]]:
    """
    Retrieve similar interview questions and answers.
    """
    try:
        # Build query
        query = question
        if job_title:
            query = f"{job_title}: {question}"
        
        # Query the collection
        results = interview_collection.query(
            query_texts=[query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        qa_pairs = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                qa_pair = {
                    "content": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "relevance_score": 1 - results['distances'][0][i] if results['distances'] else 0
                }
                qa_pairs.append(qa_pair)
        
        return qa_pairs
        
    except Exception as e:
        logger.error(f"Error retrieving similar Q&A: {str(e)}")
        return []

def store_cv_template(
    cv_text: str,
    job_title: str,
    skills: List[str],
    template_type: str = "generated"
) -> bool:
    """
    Store CV templates and examples in ChromaDB.
    """
    try:
        # Create metadata
        metadata = {
            "job_title": job_title,
            "skills": ", ".join(skills),
            "template_type": template_type,
            "timestamp": datetime.now().isoformat()
        }
        
        # Generate unique ID
        doc_id = str(uuid.uuid4())
        
        # Add to collection
        cv_collection.add(
            documents=[cv_text],
            metadatas=[metadata],
            ids=[doc_id]
        )
        
        logger.info(f"Stored CV template for job title: {job_title}")
        return True
        
    except Exception as e:
        logger.error(f"Error storing CV template: {str(e)}")
        return False

def get_similar_cvs(
    job_title: str,
    skills: List[str],
    n_results: int = 3
) -> List[Dict[str, Any]]:
    """
    Retrieve similar CV templates based on job title and skills.
    """
    try:
        # Build query
        query = f"Job Title: {job_title}\nSkills: {', '.join(skills)}"
        
        # Query the collection
        results = cv_collection.query(
            query_texts=[query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        cvs = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                cv = {
                    "content": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "relevance_score": 1 - results['distances'][0][i] if results['distances'] else 0
                }
                cvs.append(cv)
        
        return cvs
        
    except Exception as e:
        logger.error(f"Error retrieving similar CVs: {str(e)}")
        return []

def clear_collection(collection_name: str) -> bool:
    """
    Clear all documents from a collection (useful for testing).
    """
    try:
        if collection_name == "career_context":
            career_collection.delete(where={})
        elif collection_name == "interview_answers":
            interview_collection.delete(where={})
        elif collection_name == "cv_templates":
            cv_collection.delete(where={})
        else:
            logger.error(f"Unknown collection: {collection_name}")
            return False
        
        logger.info(f"Cleared collection: {collection_name}")
        return True
        
    except Exception as e:
        logger.error(f"Error clearing collection: {str(e)}")
        return False
