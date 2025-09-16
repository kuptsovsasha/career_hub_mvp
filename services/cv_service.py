from typing import Dict, List, Any, Optional
import logging

from regex import template
from weasyprint import HTML
from services.llm import ask_llm_structured
from services.db import get_similar_cvs, store_cv_template
from pydantic import BaseModel, Field
from jinja2 import Environment, FileSystemLoader
from weasyprint import HTML

# Jinja2 set up
env = Environment(loader=FileSystemLoader('templates'))
template = env.get_template('cv_template.html')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CVStructure(BaseModel):
    """Structured CV format"""
    personal_info: Dict[str, str] = Field(description="Personal information")
    professional_summary: str = Field(description="Professional summary")
    skills: List[str] = Field(description="List of skills")
    work_experience: List[Dict[str, Any]] = Field(description="Work experience entries")
    education: List[Dict[str, Any]] = Field(description="Education entries")
    certifications: Optional[List[str]] = Field(description="Certifications", default=[])
    projects: Optional[List[Dict[str, Any]]] = Field(description="Notable projects", default=[])

def generate_cv_and_pdf(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate a CV from scratch based on user-provided data.
    """
    try:
        # Extract and validate data
        personal_info = data.get("personal_info", {})
        skills = data.get("skills", [])
        experience = data.get("experience", [])
        education = data.get("education", [])
        certifications = data.get("certifications", [])
        target_role = data.get("target_role", "")
        
        # Validate required fields
        if not personal_info.get("name"):
            return {
                "success": False,
                "error": "Name is required in personal_info"
            }
        
        # Ensure lists are properly formatted
        if isinstance(skills, str):
            skills = [s.strip() for s in skills.split(",") if s.strip()]
        
        # Get similar CVs from database for context
        similar_cvs = []
        if target_role:
            similar_cvs = get_similar_cvs(target_role, skills, n_results=2)
        
        # Format context from similar CVs
        context_text = ""
        if similar_cvs:
            context_text = "\n\nExamples of similar CVs for reference:\n"
            for cv in similar_cvs[:2]:
                if cv['relevance_score'] > 0.7:
                    context_text += f"Example CV excerpt:\n{cv['content'][:300]}...\n\n"
        
        # Build structured prompt
        prompt_template = """You are a professional CV writer with expertise in creating compelling resumes.

            Create a professional CV based on the following information:

            Personal Information:
            {personal_info}

            Skills:
            {skills}

            Work Experience:
            {experience}

            Education:
            {education}

            Certifications:
            {certifications}

            Target Role: {target_role}

            {context}

            Create a well-structured CV with the following sections:
            1. Personal Information (name, email, phone, location, LinkedIn)
            2. Professional Summary (2-3 sentences highlighting key strengths)
            3. Skills (organized by category if applicable)
            4. Work Experience (reverse chronological order with achievements)
            5. Education (degrees, institutions, dates)
            6. Certifications (if any)
            7. Notable Projects (if applicable)

            Format each work experience entry with:
            - Job Title | Company | Location | Dates
            - 2-4 bullet points highlighting achievements and responsibilities
            - Use action verbs and quantify achievements where possible

            Make the CV ATS-friendly and tailored to the target role if specified.
        """

        # Prepare variables
        variables = {
            "personal_info": format_personal_info(personal_info),
            "skills": ", ".join(skills) if skills else "Not specified",
            "experience": format_experience(experience),
            "education": format_education(education),
            "certifications": ", ".join(certifications) if certifications else "None",
            "target_role": target_role or "General",
            "context": context_text
        }
        
        # Generate CV using LangChain
        structured_cv_data: CVStructure = ask_llm_structured(
            prompt_template=prompt_template,
            variables=variables,
            system_prompt="You are an expert CV writer... Return the result as a JSON object matching the provided structure.",
            output_model=CVStructure # Specify the output model
        )
        # Dump the structured CV data into a dictionary
        structured_cv_dict = structured_cv_data.model_dump()
        # Generate PDF from structured CV data
        pdf_bytes = create_pdf_from_cv_data(structured_cv_dict)

        
        return {
            "success": True,
            "pdf_bytes": pdf_bytes,
            "filename": f"CV_{data['personal_info']['name'].replace(' ', '_')}.pdf"
        }
        
    except Exception as e:
        logger.error(f"Error generating CV: {str(e)}")
        return {
            "success": False,
            "error": f"Failed to generate CV: {str(e)}"
        }

def rewrite_cv(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Rewrite an existing CV for a specific target role.
    """
    try:
        # Extract data
        cv_text = data.get("cv_text", "").strip()
        target_role = data.get("target_role", "").strip()
        optimization_focus = data.get("optimization_focus", "general")  # ats, executive, creative
        
        # Validate required fields
        if not cv_text:
            return {
                "success": False,
                "error": "CV text is required"
            }
        
        if not target_role:
            return {
                "success": False,
                "error": "Target role is required"
            }
        
        # Extract skills from the CV for context search
        extracted_skills = extract_skills_from_cv(cv_text)
        
        # Get similar CVs for the target role
        similar_cvs = get_similar_cvs(target_role, extracted_skills, n_results=3)
        
        # Format best practices from similar CVs
        best_practices = ""
        if similar_cvs:
            best_practices = "\n\nBest practices from successful CVs for this role:\n"
            for cv in similar_cvs:
                if cv['relevance_score'] > 0.75:
                    # Extract key phrases or patterns
                    best_practices += f"- Consider this approach: {cv['content'][:200]}...\n"
        
        # Build rewrite prompt
        prompt_template = """You are an expert CV optimization specialist.

            Rewrite the following CV to better fit the target role: {target_role}

            Original CV:
            {cv_text}

            Optimization Focus: {optimization_focus}

            {best_practices}

            Guidelines for rewriting:
            1. Tailor the professional summary to highlight relevant experience for {target_role}
            2. Reorganize skills to prioritize those most relevant to the target role
            3. Rewrite work experience bullets to emphasize achievements relevant to {target_role}
            4. Use keywords and phrases common in {target_role} job descriptions
            5. Ensure ATS compatibility while maintaining readability
            6. Quantify achievements wherever possible
            7. Remove or de-emphasize irrelevant information

            Based on the optimization focus:
            - If "ats": Maximize keyword density and use standard formatting
            - If "executive": Focus on strategic achievements and leadership
            - If "creative": Allow for more personality while maintaining professionalism

            Provide the complete rewritten CV, maintaining all original information but optimized for the target role.
        """

        variables = {
            "cv_text": cv_text,
            "target_role": target_role,
            "optimization_focus": optimization_focus,
            "best_practices": best_practices
        }
        
        # Generate rewritten CV
        rewritten_cv = ask_llm_structured(
            prompt_template=prompt_template,
            variables=variables,
            system_prompt="You are a CV optimization expert who helps professionals land their dream jobs."
        )
        
        # Analyze improvements made
        improvements = analyze_cv_improvements(cv_text, rewritten_cv, target_role)
        
        # Store the rewritten CV
        store_success = store_cv_template(
            cv_text=rewritten_cv,
            job_title=target_role,
            skills=extracted_skills,
            template_type=f"rewritten_{optimization_focus}"
        )
        
        if not store_success:
            logger.warning("Failed to store rewritten CV in ChromaDB")
        
        return {
            "success": True,
            "original_cv": cv_text,
            "rewritten_cv": rewritten_cv,
            "target_role": target_role,
            "optimization_focus": optimization_focus,
            "improvements": improvements,
            "word_count_before": len(cv_text.split()),
            "word_count_after": len(rewritten_cv.split())
        }
        
    except Exception as e:
        logger.error(f"Error rewriting CV: {str(e)}")
        return {
            "success": False,
            "error": f"Failed to rewrite CV: {str(e)}"
        }

def format_personal_info(info: Dict[str, str]) -> str:
    """Format personal information for prompt."""
    formatted = []
    for key, value in info.items():
        if value:
            formatted.append(f"{key.title()}: {value}")
    return "\n".join(formatted) if formatted else "Not provided"

def format_experience(experience: List[Any]) -> str:
    """Format work experience for prompt."""
    if not experience:
        return "No experience provided"
    
    formatted = []
    for i, exp in enumerate(experience, 1):
        if isinstance(exp, dict):
            entry = f"{i}. {exp.get('title', 'Position')} at {exp.get('company', 'Company')}"
            if exp.get('duration'):
                entry += f" ({exp['duration']})"
            if exp.get('description'):
                entry += f"\n   {exp['description']}"
            formatted.append(entry)
        else:
            formatted.append(f"{i}. {str(exp)}")
    
    return "\n".join(formatted)

def format_education(education: List[Any]) -> str:
    """Format education for prompt."""
    if not education:
        return "No education provided"
    
    formatted = []
    for i, edu in enumerate(education, 1):
        if isinstance(edu, dict):
            entry = f"{i}. {edu.get('degree', 'Degree')} from {edu.get('institution', 'Institution')}"
            if edu.get('year'):
                entry += f" ({edu['year']})"
            formatted.append(entry)
        else:
            formatted.append(f"{i}. {str(edu)}")
    
    return "\n".join(formatted)

def parse_cv_structure(cv_text: str, personal_info: Dict, skills: List, 
                      experience: List, education: List) -> Dict[str, Any]:
    """Parse CV text into structured format."""
    # This is a simplified parser - in production, you might use more sophisticated NLP
    return {
        "personal_info": personal_info,
        "professional_summary": extract_summary(cv_text),
        "skills": skills,
        "work_experience": experience,
        "education": education,
        "full_text": cv_text
    }

def extract_summary(cv_text: str) -> str:
    """Extract professional summary from CV text."""
    lines = cv_text.split('\n')
    summary_lines = []
    in_summary = False
    
    for line in lines:
        if any(keyword in line.lower() for keyword in ['summary', 'profile', 'objective']):
            in_summary = True
            continue
        elif in_summary and line.strip() and not any(keyword in line.lower() 
                                                     for keyword in ['experience', 'education', 'skills']):
            summary_lines.append(line.strip())
        elif in_summary and not line.strip():
            break
    
    return ' '.join(summary_lines) if summary_lines else "Professional seeking new opportunities"

def extract_skills_from_cv(cv_text: str) -> List[str]:
    """Extract skills mentioned in CV text."""
    # Simple extraction - could be enhanced with NLP
    skills = []
    lines = cv_text.split('\n')
    in_skills = False
    
    for line in lines:
        if 'skills' in line.lower():
            in_skills = True
            continue
        elif in_skills and line.strip():
            # Extract comma-separated skills or bullet points
            if ',' in line:
                skills.extend([s.strip() for s in line.split(',') if s.strip()])
            elif line.startswith(('•', '-', '*')):
                skills.append(line.lstrip('•-* ').strip())
        elif in_skills and not line.strip():
            break
    
    return skills[:10]  # Limit to top 10 skills

def analyze_cv_improvements(original: str, rewritten: str, target_role: str) -> List[str]:
    """Analyze improvements made in CV rewrite."""
    improvements = []
    
    # Check for target role keywords
    target_keywords = target_role.lower().split()
    original_lower = original.lower()
    rewritten_lower = rewritten.lower()
    
    for keyword in target_keywords:
        if keyword in rewritten_lower and keyword not in original_lower:
            improvements.append(f"Added relevant keyword: {keyword}")
    
    # Check for quantification
    import re
    original_numbers = len(re.findall(r'\d+%?', original))
    rewritten_numbers = len(re.findall(r'\d+%?', rewritten))
    if rewritten_numbers > original_numbers:
        improvements.append("Added quantified achievements")
    
    # Check for action verbs
    action_verbs = ['led', 'managed', 'developed', 'implemented', 'achieved', 'improved']
    for verb in action_verbs:
        if verb in rewritten_lower and verb not in original_lower:
            improvements.append(f"Added strong action verb: {verb}")
    
    if not improvements:
        improvements.append("Optimized overall structure and formatting")
        improvements.append("Tailored content to target role")
    
    return improvements


def create_pdf_from_cv_data(structured_cv: Dict[str, Any]) -> bytes:
    """
    Render HTML template with CV data and convert it to PDF.
    """
    try:
        print(structured_cv)
        # Render HTML with Jinja2
        html_out = template.render(structured_cv=structured_cv)

        # Create PDF in memory
        pdf_bytes = HTML(string=html_out).write_pdf()
        return pdf_bytes
    except Exception as e:
        logger.error(f"Error creating PDF: {str(e)}")
        raise
