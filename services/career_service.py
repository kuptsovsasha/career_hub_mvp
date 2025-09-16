import json
from typing import Dict, List, Any
import logging
import demo_profile
from services.llm import ask_llm_structured
from services.db import get_relevant_context, store_career_context
from pydantic import BaseModel, Field

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SalaryRange(BaseModel):
    min: int
    max: int
    average: int
    currency: str

class LLMInsightResponse(BaseModel):
    salary_range: SalaryRange
    growth_potential: str
    market_demand: str
    required_skills: List[str]
    career_progression: List[str]

class CareerAdvice(BaseModel):
    """Structured career advice response"""
    next_steps: List[str] = Field(description="Next career steps recommendations")
    recommended_certifications: List[str] = Field(description="Recommended certifications")
    skills_to_improve: List[str] = Field(description="Skills to develop or improve")
    general_advice: str = Field(description="General career advice")
    career_path_options: List[str] = Field(description="Potential career path options")

def generate_career_overview(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate career advice based on job title, skills, and job history.
    First checks ChromaDB for relevant context, then uses LLM to generate advice.
    """
    try:
        # Extract data with validation
        job_title = data.get("job_title", "").strip()
        job_history = data.get("experiences", [])
        certifications = data.get("certificates", [])
        # Extract skills from job history
        unique_skills = set()
        for experience in job_history:
            for skill in experience.get("skills", []):
                unique_skills.add(skill.get("name"))

        # Convert `set` back to `list` for further use
        skills_list = list(unique_skills)
        # refactore job history
        job_history_list = []
        for experience in job_history:
            title = experience.get("title", "N/A")
            # Add organization name if it exists
            org_name = experience.get("organisationName")
            if org_name:
                job_history_list.append(f"{title} at {org_name}")
            else:
                job_history_list.append(title)
        # get certifications
        certifications_list = [cert.get("name", "N/A") for cert in certifications]
        # Validate required fields
        if not job_title:
            return {
                "success": False,
                "error": "Job title is required"
            }
        
        # Retrieve relevant context from ChromaDB
        contexts = get_relevant_context(
            job_title,
            skills=skills_list,
            certifications=certifications_list,
            job_history=job_history_list
        )
        print("Retrieved contexts:", contexts)
        # Format context for prompt
        context_text = ""
        if contexts:
            context_text = "\n\nRelevant context from previous career advice:\n"
            for ctx in contexts[:3]:  # Use top 3 most relevant
                if ctx['relevance_score'] > 0.7:  # Only use highly relevant context
                    context_text += f"- {ctx['content'][:500]}...\n"
        print("Context Text:", context_text)
        # Build structured prompt template
        prompt_template = """You are an experienced career coach with deep knowledge of career progression and industry trends.

            Based on the following information about a professional:
            Job Title: {job_title}
            Skills: {skills}
            Job History: {job_history}

            {context}

            Provide comprehensive career advice including:
            1. Next Career Steps: List 3-5 specific next career steps they should consider
            2. Recommended Certifications: List relevant certifications that would boost their career
            3. Skills to Improve: List key skills they should develop or improve
            4. Career Path Options: List 2-3 potential career paths they could pursue
            5. General Advice: Provide personalized career advice based on their background

            Format your response as a detailed, actionable career plan. Be specific and practical.
        """

        # Prepare variables for the template
        variables = {
            "job_title": job_title,
            "skills": ", ".join(skills_list) if skills_list else "Not specified",
            "job_history": ", ".join(job_history_list) if job_history_list else "Not specified",
            "certifications": ", ".join(certifications_list) if certifications_list else "Not specified",
            "context": context_text
        }
        
        # Generate advice using LangChain
        advice_text = ask_llm_structured(
            prompt_template=prompt_template,
            variables=variables,
            system_prompt="You are a professional career coach specializing in tech careers."
        )
        
        # Parse the response into structured format
        structured_advice = parse_career_advice(advice_text)
        
        # Store the generated advice in ChromaDB for future reference
        store_success = store_career_context(
            job_title=job_title,
            skills=skills_list,
            job_history=job_history_list,
            certifications=certifications_list,
            advice=advice_text,
            additional_metadata={
                "next_steps_count": len(structured_advice.get("next_steps", [])),
                "certifications_count": len(structured_advice.get("recommended_certifications", []))
            }
        )
        
        if not store_success:
            logger.warning("Failed to store career advice in ChromaDB")
        
        # Return structured response
        return {
            "success": True,
            "job_title": job_title,
            "current_skills": skills_list,
            "job_history": job_history_list,
            "advice": structured_advice,
            "raw_advice": advice_text,
            "context_used": len(contexts) > 0
        }
        
    except Exception as e:
        logger.error(f"Error generating career overview: {str(e)}")
        return {
            "success": False,
            "error": f"Failed to generate career advice: {str(e)}"
        }

def parse_career_advice(advice_text: str) -> Dict[str, Any]:
    """
    Parse the LLM response into structured format.
    This is a simple parser - could be enhanced with more sophisticated NLP.
    """
    try:
        lines = advice_text.split('\n')
        
        structured = {
            "next_steps": [],
            "recommended_certifications": [],
            "skills_to_improve": [],
            "career_path_options": [],
            "general_advice": ""
        }
        
        current_section = None
        general_advice_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Detect sections
            if "next career step" in line.lower() or "career steps" in line.lower():
                current_section = "next_steps"
            elif "certification" in line.lower():
                current_section = "recommended_certifications"
            elif "skill" in line.lower() and ("improve" in line.lower() or "develop" in line.lower()):
                current_section = "skills_to_improve"
            elif "career path" in line.lower():
                current_section = "career_path_options"
            elif "general advice" in line.lower() or "advice:" in line.lower():
                current_section = "general_advice"
            elif line.startswith(('-', '•', '*', '1.', '2.', '3.', '4.', '5.')):
                # This is a list item
                item = line.lstrip('-•*0123456789. ')
                if current_section and current_section != "general_advice":
                    structured[current_section].append(item)
                elif current_section == "general_advice":
                    general_advice_lines.append(item)
            elif current_section == "general_advice":
                general_advice_lines.append(line)
        
        # Compile general advice
        structured["general_advice"] = " ".join(general_advice_lines)
        
        # If parsing didn't work well, return the full text as general advice
        if not any([structured["next_steps"], structured["recommended_certifications"], 
                   structured["skills_to_improve"], structured["career_path_options"]]):
            structured["general_advice"] = advice_text
            # Try to extract some basic recommendations
            structured["next_steps"] = ["Review the career advice provided", 
                                       "Identify areas for improvement", 
                                       "Create an action plan"]
        
        return structured
        
    except Exception as e:
        logger.error(f"Error parsing career advice: {str(e)}")
        return {
            "next_steps": ["Review the career advice provided"],
            "recommended_certifications": [],
            "skills_to_improve": [],
            "career_path_options": [],
            "general_advice": advice_text
        }

def get_career_insights(job_title: str) -> Dict[str, Any]:
    """
    Get quick career insights for a specific job title.
    """
    try:
        prompt_template = """
            Analyze the career profile for the job title: "{job_title}".
            Your response MUST be ONLY a valid JSON object...
            {{
                "salary_range": {{ "min": <integer>, "max": <integer>, "average": <integer>, "currency": "<string>" }},
                "growth_potential": "<string>",
                "market_demand": "<string>",
                "required_skills": ["<string>", "..."],
                "career_progression": ["<string>", "..."]
            }}
        """

        variables = {"job_title": job_title}
        system_prompt = "You are a career insights analyst..."

        # 2. Call the GENERIC, UNCHANGED LLM function
        raw_insights = ask_llm_structured(
            prompt_template=prompt_template,
            variables=variables,
            system_prompt=system_prompt
        )

        # 3. Validate and transform the SPECIFIC response
        try:
            parsed_insights = json.loads(raw_insights)
        except json.JSONDecodeError:
            # Handle cases where the LLM returns a non-JSON string
            logger.error("LLM returned an invalid JSON string.")
            raise ValueError("Failed to decode JSON from LLM response.")
        validated_insights = LLMInsightResponse.model_validate(parsed_insights)
        return validated_insights
        
    except Exception as e:
        logger.error(f"Error getting career insights: {str(e)}")
        return {
            "success": False,
            "error": f"Failed to get career insights: {str(e)}"
        }
