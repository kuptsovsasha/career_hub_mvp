import json
from typing import Dict, List, Any, Optional
import logging
from services.llm import ask_llm_structured
from services.db import store_interview_answer, get_similar_interview_qa
from werkzeug.datastructures import FileStorage
from pydantic import BaseModel, Field

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class InterviewQuestion(BaseModel):
    """Structured interview question"""
    question: str = Field(description="The interview question")
    category: str = Field(description="Question category (behavioral, technical, etc.)")
    difficulty: str = Field(description="Difficulty level (easy, medium, hard)")
    sample_answer_points: List[str] = Field(description="Key points for a good answer")

class InterviewFeedback(BaseModel):
    """Structured interview feedback"""
    overall_score: int = Field(description="Overall score out of 10")
    strengths: List[str] = Field(description="Strengths in the answer")
    weaknesses: List[str] = Field(description="Areas for improvement")
    suggestions: List[str] = Field(description="Specific suggestions")
    improved_answer: str = Field(description="Example of an improved answer")

def get_interview_questions(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate top interview questions for a given job title.
    """
    try:
        # Extract and validate data
        job_title = data.get("job_title", "").strip()
        question_type = data.get("question_type", "mixed")  # behavioral, technical, mixed
        difficulty = data.get("difficulty", "medium")  # easy, medium, hard
        count = data.get("count", 5)
        
        # Validate required fields
        if not job_title:
            return {
                "success": False,
                "error": "Job title is required"
            }
        
        # Get similar questions from database
        similar_qa = get_similar_interview_qa(f"{job_title} interview questions", job_title)
        
        # Format context from similar Q&As
        context_text = ""
        if similar_qa:
            context_text = "\n\nExamples of questions asked for similar roles:\n"
            for qa in similar_qa[:2]:
                if qa['relevance_score'] > 0.7:
                    context_text += f"- {qa['content'][:200]}...\n"
        
        # Build structured prompt
        prompt_template = """You are an experienced interview coach and hiring manager.

            Generate {count} interview questions for the role: {job_title}
            Question Type: {question_type}
            Difficulty Level: {difficulty}

            {context}

            Return your response as a single, valid JSON array of objects. Do NOT include any introductory text or markdown formatting. Each object in the array should represent a single question and have the following keys: "question", "category", "purpose", "key_points".
            The "key_points" value should be an array of strings.
            The "category" should be one of: "behavioral", "technical", "situational".

            Example format:
            [
                {{
                    "question": "Tell me about a time you had a conflict with a coworker.",
                    "category": "behavioral",
                    "purpose": "To assess conflict resolution and interpersonal skills.",
                    "key_points": ["Describe the situation clearly.", "Explain the actions you took.", "Detail the positive outcome."]
                }}
            ]
        """

        variables = {
            "job_title": job_title,
            "question_type": question_type,
            "difficulty": difficulty,
            "count": count,
            "context": context_text
        }
        
        # Generate questions
        questions_json_string = ask_llm_structured(
            prompt_template=prompt_template,
            variables=variables,
            system_prompt="You are an expert interviewer who returns responses in pure JSON format."
        )
        # Parse questions into structured format
        print(f"Questions JSON String: {questions_json_string}")
        try:
            parsed_questions = parse_llm_json_string(questions_json_string) 
        except Exception:
            # If parsing fails, log the error and return a user-friendly message
            logger.error(f"Failed to parse JSON from LLM: {questions_json_string}")
            return {"success": False, "error": "Failed to generate structured questions."}

        # Enrich data for frontend
        final_questions = []
        for q in parsed_questions:
            q['difficulty'] = difficulty  # Add difficulty level from request
            if 'category' in q:
                q['type'] = q.pop('category') # Rewrite 'category' to 'type' to match FE code
            final_questions.append(q)

        # Store questions for future reference
        for q in final_questions:
            store_interview_answer(
                question=q["question"],
                answer="",
                job_title=job_title
            )
        
        return {
            "success": True,
            "job_title": job_title,
            "questions": final_questions,
        }
        
    except Exception as e:
        logger.error(f"Error generating interview questions: {str(e)}")
        return {
            "success": False,
            "error": f"Failed to generate questions: {str(e)}"
        }


def evaluate_entire_quiz(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluate a user's entire quiz performance for holistic feedback.
    """
    try:
        # Extract data
        job_title = data.get("job_title", "")
        evaluation_criteria = data.get("evaluation_criteria", "standard")
        qa_pairs = data.get("qa_pairs", []) # [{ "question": "...", "answer": "..." }]
        
        if not qa_pairs:
            return {"success": False, "error": "No question-answer pairs provided"}

        # Format all Q&A pairs into a single string for the prompt
        interview_transcript = ""
        for i, pair in enumerate(qa_pairs):
            interview_transcript += f"Question {i+1}: {pair.get('question', '')}\n"
            interview_transcript += f"Answer {i+1}: {pair.get('answer', '')}\n\n"

        # Build the new holistic evaluation prompt
        prompt_template = """You are a world-class interview coach providing a final debrief after a practice session.

            The candidate was interviewing for the role of: {job_title}
            The evaluation criteria were: {evaluation_criteria}

            Here is the full transcript of their answers:
            ---
            {interview_transcript}
            ---

            Provide a holistic evaluation of the entire interview. Your response must be in a valid JSON format. 
            Be strict. If the candidate does not provide the required answer, the evaluation should be 0. 

            The JSON object should have two main keys: "summary" and "breakdown".

            1.  The "summary" object should contain:
                - "overall_score": An integer score from 1 to 100 for the entire performance.
                - "overall_feedback": A paragraph summarizing their performance, written in an encouraging tone.
                - "general_strengths": An array of 2-3 strings highlighting consistent strengths across all answers (e.g., "Great use of the STAR method", "Confident communication").
                - "general_improvements": An array of 2-3 strings for high-level areas to work on (e.g., "Needs to provide more quantifiable results", "Could structure technical answers more clearly").

            2.  The "breakdown" object should be an array, where each element is an object corresponding to one question. Each object in the array should have:
                - "question": The original question text.
                - "score": An integer score (1-100) for this specific answer.
                - "feedback": A short paragraph of feedback on this answer.
                - "strengths": An array of 1-2 strings with specific strengths for this answer.
                - "improvements": An array of 1-2 strings with specific improvements for this answer.

            Analyze for patterns, consistency, and overall narrative. Be constructive and actionable.
        """

        variables = {
            "job_title": job_title or "General",
            "evaluation_criteria": evaluation_criteria,
            "interview_transcript": interview_transcript
        }
        
        # Generate feedback
        feedback_json_string = ask_llm_structured(
            prompt_template=prompt_template,
            variables=variables,
            system_prompt="You are an expert interview coach who returns responses in pure, valid JSON format."
        )
        
        # Parse the entire JSON string into a dictionary
        # You might need to adjust your existing `parse_llm_json_string` or use a simple `json.loads`
        try:
            # --- FIX STARTS HERE ---
            # 1. Find the first '{' and the last '}' in the string from the LLM.
            start_index = feedback_json_string.find('{')
            end_index = feedback_json_string.rfind('}')

            # 2. If both are found, slice the string to get only the JSON part.
            if start_index != -1 and end_index != -1:
                json_only_string = feedback_json_string[start_index : end_index + 1]
                full_feedback = json.loads(json_only_string)
            else:
                # If no JSON is found, raise an error.
                raise json.JSONDecodeError("No JSON object found in the LLM response.", feedback_json_string, 0)
            # --- FIX ENDS HERE ---
            
            print(f"Full Feedback Parsed: {full_feedback}")

        except json.JSONDecodeError:
            logger.error(f"Failed to parse quiz feedback JSON from LLM: {feedback_json_string}")
            return {"success": False, "error": "Failed to parse structured feedback for the quiz."}


        # Storing can be done here if needed, perhaps summarizing the session
        # ...
        
        response = {
            "success": True,
            "evaluation": full_feedback
        }
        
        return response
        
    except Exception as e:
        logger.error(f"Error in evaluate_entire_quiz: {str(e)}")
        return {
            "success": False,
            "error": f"Failed to evaluate quiz: {str(e)}"
        }


def evaluate_interview_answer(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluate a user's interview answer (text or audio).
    """
    try:
        # Extract data
        question = data.get("question", "").strip()
        answer_text = data.get("answer_text", "").strip()
        job_title = data.get("job_title", "")
        evaluation_criteria = data.get("evaluation_criteria", "standard")
        
        # Validate required fields
        if not question:
            return {
                "success": False,
                "error": "Question is required"
            }
        
        # Get similar Q&As for context
        similar_qa = get_similar_interview_qa(question, job_title)
        
        # Format best answer examples
        best_examples = ""
        if similar_qa:
            best_examples = "\n\nExamples of good answers to similar questions:\n"
            for qa in similar_qa[:2]:
                if qa['relevance_score'] > 0.75 and "Answer:" in qa['content']:
                    best_examples += f"Example: {qa['content'][:300]}...\n"
        
        # Build evaluation prompt
        prompt_template = """You are an experienced interview coach and hiring manager.

            Evaluate the following interview answer:

            Question: {question}
            Job Title: {job_title}
            Answer: {answer_text}

            Evaluation Criteria: {evaluation_criteria}

            {best_examples}

            Provide detailed feedback including:

            1. Overall Score (1-10): Rate the answer quality
            2. Strengths: List 2-3 specific strengths in the answer
            3. Weaknesses: List 2-3 areas that need improvement
            4. Specific Suggestions: Provide 3-4 actionable suggestions
            5. Improved Answer: Provide an example of how they could improve their answer

            Consider these aspects:
            - Relevance to the question
            - Structure and clarity (STAR method for behavioral questions)
            - Specific examples and quantifiable results
            - Communication skills and confidence
            - Technical accuracy (for technical questions)
            - Leadership qualities (for leadership roles)

            For {evaluation_criteria} evaluation:
            - If "technical": Focus on technical accuracy and problem-solving approach
            - If "leadership": Emphasize leadership examples and strategic thinking
            - If "standard": Balance all aspects equally

            Be constructive and encouraging while being honest about areas for improvement.
        """

        variables = {
            "question": question,
            "job_title": job_title or "General",
            "answer_text": answer_text,
            "evaluation_criteria": evaluation_criteria,
            "best_examples": best_examples
        }
        
        # Generate feedback
        feedback_text = ask_llm_structured(
            prompt_template=prompt_template,
            variables=variables,
            system_prompt="You are a supportive interview coach who provides constructive feedback."
        )
        
        # Parse feedback into structured format
        structured_feedback = parse_interview_feedback(feedback_text)
        
        # Analyze answer metrics
        answer_metrics = analyze_answer_metrics(answer_text)
        
        # Store the Q&A with feedback
        store_success = store_interview_answer(
            question=question,
            answer=answer_text,
            job_title=job_title,
            feedback=feedback_text
        )
        
        if not store_success:
            logger.warning("Failed to store interview Q&A in ChromaDB")
        
        response = {
            "success": True,
            "question": question,
            "answer": answer_text,
            "feedback": structured_feedback,
            "raw_feedback": feedback_text,
            "metrics": answer_metrics,
            "job_title": job_title,
            "evaluation_criteria": evaluation_criteria
        }
        
        return response
        
    except Exception as e:
        logger.error(f"Error evaluating interview answer: {str(e)}")
        return {
            "success": False,
            "error": f"Failed to evaluate answer: {str(e)}"
        }

def parse_interview_questions(questions_text: str) -> List[Dict[str, Any]]:
    """Parse generated questions into structured format."""
    questions = []
    current_question = {}
    lines = questions_text.split('\n')
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        if line.startswith('### Question') and ':' in line:
            print(f"Parsing line: {line}")
            # Save previous question if exists
            if current_question:
                questions.append(current_question)
            
            # Start new question
            current_question = {
                "question": line.split(':', 1)[1].strip(),
                "category": "general",
                "purpose": "",
                "key_points": []
            }
        elif line.startswith('Category:'):
            print(f"Parsing line: {line}")
            current_question["category"] = line.split(':', 1)[1].strip()
        elif line.startswith('Purpose:'):
            print(f"Parsing line: {line}")
            current_question["purpose"] = line.split(':', 1)[1].strip()
        elif line.startswith('Key Answer Points:'):
            # Following lines will be key points
            pass
        elif line.startswith('-') and current_question:
            print(f"Parsing line: {line}")
            current_question["key_points"].append(line.lstrip('- ').strip())
    
    # Don't forget the last question
    if current_question:
        questions.append(current_question)
    
    # Ensure we have at least some questions
    if not questions:
        questions = [{
            "question": "Tell me about yourself and your background",
            "category": "general",
            "purpose": "Assess communication skills and relevance",
            "key_points": ["Clear communication", "Relevant experience", "Career goals"]
        }]
    
    return questions

def parse_interview_feedback(feedback_text: str) -> Dict[str, Any]:
    """Parse feedback into structured format."""
    feedback = {
        "overall_score": 5,
        "strengths": [],
        "weaknesses": [],
        "suggestions": [],
        "improved_answer": ""
    }
    
    lines = feedback_text.split('\n')
    current_section = None
    improved_answer_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Detect score
        if 'score' in line.lower() and any(str(i) in line for i in range(1, 11)):
            for i in range(1, 11):
                if str(i) in line:
                    feedback["overall_score"] = i
                    break
        
        # Detect sections
        elif 'strength' in line.lower():
            current_section = "strengths"
        elif 'weakness' in line.lower() or 'improvement' in line.lower():
            current_section = "weaknesses"
        elif 'suggestion' in line.lower():
            current_section = "suggestions"
        elif 'improved answer' in line.lower() or 'example answer' in line.lower():
            current_section = "improved_answer"
        
        # Add content to sections
        elif line.startswith(('-', '•', '*', '1.', '2.', '3.')):
            item = line.lstrip('-•*0123456789. ')
            if current_section in ["strengths", "weaknesses", "suggestions"]:
                feedback[current_section].append(item)
        elif current_section == "improved_answer":
            improved_answer_lines.append(line)
    
    # Compile improved answer
    feedback["improved_answer"] = ' '.join(improved_answer_lines)
    
    # Ensure we have some feedback
    if not any([feedback["strengths"], feedback["weaknesses"], feedback["suggestions"]]):
        feedback["strengths"] = ["Attempted to answer the question"]
        feedback["weaknesses"] = ["Could provide more specific examples"]
        feedback["suggestions"] = ["Use the STAR method", "Include quantifiable results"]
    
    return feedback

def analyze_answer_metrics(answer_text: str, transcription_details: Optional[Dict] = None) -> Dict[str, Any]:
    """Analyze answer metrics for additional insights."""
    metrics = {
        "word_count": len(answer_text.split()),
        "sentence_count": answer_text.count('.') + answer_text.count('!') + answer_text.count('?'),
        "average_words_per_sentence": 0,
        "has_examples": any(keyword in answer_text.lower() for keyword in ['example', 'instance', 'specifically']),
        "has_numbers": any(char.isdigit() for char in answer_text),
        "uses_action_verbs": False
    }
    
    # Calculate average words per sentence
    if metrics["sentence_count"] > 0:
        metrics["average_words_per_sentence"] = metrics["word_count"] / metrics["sentence_count"]
    
    # Check for action verbs
    action_verbs = ['led', 'managed', 'created', 'developed', 'implemented', 'achieved', 'improved']
    metrics["uses_action_verbs"] = any(verb in answer_text.lower() for verb in action_verbs)
    
    # Add audio metrics if available
    if transcription_details:
        metrics["speaking_duration"] = transcription_details.get("duration", 0)
        metrics["words_per_minute"] = 0
        if metrics["speaking_duration"] > 0:
            metrics["words_per_minute"] = (metrics["word_count"] / metrics["speaking_duration"]) * 60
    
    return metrics

def get_all_tips(job_title: str) -> Dict[str, Any]:
    """
    Gets interview tips for all categories for a specific role.
    """
    try:
        tip_categories = ["general", "behavioral", "technical"]
        all_tips = {}

        # Iterate over each category and fetch tips
        for category in tip_categories:
            # Use existing logic to get tips for a single type
            response = get_single_type_tips(job_title, category)
            if response["success"]:
                all_tips[category] = response["tips"]
            else:
                # If there was an error for a category, log it
                all_tips[category] = []
                logger.warning(f"Could not fetch tips for category '{category}' for job '{job_title}'")
        
        return {
            "success": True,
            "job_title": job_title,
            "tips": all_tips # Structure expected by the frontend
        }

    except Exception as e:
        logger.error(f"Error getting all interview tips: {str(e)}")
        return {"success": False, "error": f"Failed to get all interview tips: {str(e)}"}


def get_single_type_tips(job_title: str, interview_type: str) -> Dict[str, Any]:
    """
    Get interview preparation tips for a specific role and a single interview type.
    """
    try:
        # Update the prompt to ensure it returns a simple list of tips (array of strings),
        # as your frontend component expects this format.
        prompt_template = """Provide a list of 5-7 practical {interview_type} interview preparation tips for a {job_title} role.
        
        Return the response ONLY as a JSON array of strings. For example:
        ["Tip 1", "Tip 2", "Tip 3"]
        """

        variables = {
            "job_title": job_title,
            "interview_type": interview_type
        }
        
        tips_list = ask_llm_structured(
            prompt_template=prompt_template,
            variables=variables,
            system_prompt="You are an interview preparation expert who returns responses in pure JSON format."
        )
        cleaned_tips_list = parse_llm_json_string(tips_list)
        return {
            "success": True,
            "job_title": job_title,
            "interview_type": interview_type,
            "tips": cleaned_tips_list # Now this is a list, not a complex object
        }
        
    except Exception as e:
        logger.error(f"Error getting single type tips: {str(e)}")
        return {
            "success": False,
            "error": f"Failed to get interview tips: {str(e)}"
        }

def parse_llm_json_string(llm_output: any) -> list:
    """Cleans and parses a string containing a JSON array from an LLM response."""
    # If LLM unexpectedly returned a proper list, just return it
    if isinstance(llm_output, list):
        return llm_output

    # If it's not a string, we can't process it
    if not isinstance(llm_output, str):
        return []

    try:
        # Find the start of the array '[' and the end ']'
        start_index = llm_output.find('[')
        end_index = llm_output.rfind(']')

        # if array is not found
        if start_index == -1 or end_index == -1:
            return []

        # Extract the clean JSON string
        json_string = llm_output[start_index : end_index + 1]

        # Parse the string into a Python list
        return json.loads(json_string)
        
    except (json.JSONDecodeError, TypeError):
        # Return an empty list in case of parsing error
        return []