import io
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge
import logging
from services.whisper_service import transcribe_audio_with_timestamps
from services.career_service import generate_career_overview, get_career_insights
from services.cv_service import generate_cv_and_pdf, rewrite_cv
from services.interview_service import (
    get_all_tips,
    get_interview_questions, 
    evaluate_interview_answer,
    get_single_type_tips,
    evaluate_entire_quiz
)
from config import DEBUG, HOST, PORT, MAX_AUDIO_SIZE
from demo_profile import demo_profile

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Configure max file size
app.config['MAX_CONTENT_LENGTH'] = MAX_AUDIO_SIZE

# Error handlers
@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(e):
    return jsonify({
        "success": False,
        "error": f"File too large. Maximum size is {MAX_AUDIO_SIZE / (1024*1024)}MB"
    }), 413

@app.errorhandler(Exception)
def handle_exception(e):
    logger.error(f"Unhandled exception: {str(e)}")
    return jsonify({
        "success": False,
        "error": "An internal server error occurred"
    }), 500

# Health check endpoint
@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "service": "Career Hub MVP API",
        "version": "1.0.0"
    }), 200

# Career Overview endpoints
@app.route("/api/v1/career/overview", methods=["GET"])
def career_overview():
    """Generate career overview and advice"""
    try:
        # get demo data
        data = demo_profile
        # data = request.get_json()
        if not data:
            return jsonify({
                "success": False,
                "error": "No data provided"
            }), 400
        
        result = generate_career_overview(data)
        
        if result.get("success"):
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        logger.error(f"Error in career overview: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route("/api/v1/career/insights", methods=["GET"])
def career_insights():
    """Get quick career insights for a job title"""
    job_title = 'python developer' # for demonstration purposes
    try:
        result = get_career_insights(job_title)
        
        
        response_payload = {
            "job_title": job_title,
            **result.model_dump()
        }
        return jsonify(response_payload), 200
            
    except Exception as e:
        logger.error(f"Error getting career insights: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# CV Helper endpoints
@app.route("/api/v1/cv/generate", methods=["POST"])
def cv_generate():
    """Generate CV from scratch"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "error": "No data provided"}), 400
        
        result = generate_cv_and_pdf(data)
        
        if result.get("success"):
            # Send the file to the user
            return send_file(
                io.BytesIO(result["pdf_bytes"]),
                mimetype='application/pdf',
                as_attachment=True,
                download_name=result["filename"]
            )
        else:
            return jsonify(result), 400
            
    except Exception as e:
        logger.error(f"Error in /cv/generate endpoint: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/v1/cv/rewrite", methods=["POST"])
def cv_rewrite():
    """Rewrite existing CV for target role"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                "success": False,
                "error": "No data provided"
            }), 400
        
        result = rewrite_cv(data)
        
        if result.get("success"):
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        logger.error(f"Error rewriting CV: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# Interview Assistant endpoints
@app.route("/api/v1/interview/questions", methods=["POST"])
def interview_questions():
    """Get interview questions for a job title"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({
                "success": False,
                "error": "No data provided"
            }), 400
        
        result = get_interview_questions(data)
        
        if result.get("success"):
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        logger.error(f"Error getting interview questions: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/api/v1/interview/evaluate", methods=["POST"])
def interview_evaluate():
    """Evaluate interview answer (text only)."""
    try:
        # Логіка для обробки аудіофайлів видалена.
        # Тепер ми очікуємо тільки JSON.
        data = request.get_json()
        if not data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Переконуємось, що answer_text існує, оскільки це тепер єдиний спосіб відповіді
        if not data.get("answer_text"):
            return jsonify({
                "success": False,
                "error": "Answer text is required"
            }), 400

        result = evaluate_interview_answer(data)
        
        if result.get("success"):
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        logger.error(f"Error evaluating interview answer: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500
    
@app.route("/api/v1/interview/evaluate-quiz", methods=["POST"])
def interview_evaluate_quiz():
    """Evaluate an entire quiz session."""
    try:
        data = request.get_json()
        if not data or "qa_pairs" not in data:
            return jsonify({
                "success": False,
                "error": "No quiz data or qa_pairs provided"
            }), 400

        result = evaluate_entire_quiz(data)
        
        if result.get("success"):
            return jsonify(result), 200
        else:
            return jsonify(result), 400
            
    except Exception as e:
        logger.error(f"Error evaluating entire quiz: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/api/v1/interview/transcribe", methods=["POST"])
def interview_transcribe():
    """Transcribe an audio file and return the text."""
    try:
        if 'audio_file' not in request.files:
            return jsonify({
                "success": False, 
                "error": "No audio file provided"
            }), 400
        
        audio_file = request.files['audio_file']
        
        if audio_file.filename == '':
            return jsonify({
                "success": False, 
                "error": "No audio file selected"
            }), 400

        # Викликаємо вашу існуючу функцію для транскрипції
        transcription_result = transcribe_audio_with_timestamps(audio_file)
        
        if "error" in transcription_result:
            return jsonify({
                "success": False,
                "error": f"Transcription failed: {transcription_result['error']}"
            }), 500
        
        return jsonify({
            "success": True,
            "transcript": transcription_result.get("text", "")
        }), 200

    except Exception as e:
        logger.error(f"Error transcribing audio: {str(e)}")
        return jsonify({
            "success": False, 
            "error": str(e)
        }), 500

@app.route("/api/v1/interview/tips/<job_title>", methods=["GET"])
def interview_tips(job_title: str):
    """Get interview preparation tips"""
    try:
        interview_type = request.args.get("type") # get interview type

        if interview_type:
            # If type is specified, get tips for that type
            result = get_single_type_tips(job_title, interview_type)
        else:
            # If type is not specified, get tips for all types
            result = get_all_tips(job_title)

        if result.get("success"):
            return jsonify(result), 200
        else:
            return jsonify(result), 400

    except Exception as e:
        logger.error(f"Error in interview_tips endpoint: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500

# API documentation endpoint
@app.route("/api/v1/docs", methods=["GET"])
def api_docs():
    """Return API documentation"""
    docs = {
        "service": "Career Hub MVP API",
        "version": "1.0.0",
        "endpoints": {
            "career": {
                "POST /api/v1/career/overview": {
                    "description": "Generate career overview and advice",
                    "body": {
                        "job_title": "string (required)",
                        "skills": "array of strings or comma-separated string",
                        "job_history": "array of strings or comma-separated string"
                    }
                },
                "GET /api/v1/career/insights/<job_title>": {
                    "description": "Get quick career insights for a job title"
                }
            },
            "cv": {
                "POST /api/v1/cv/generate": {
                    "description": "Generate CV from scratch",
                    "body": {
                        "personal_info": {
                            "name": "string (required)",
                            "email": "string",
                            "phone": "string",
                            "location": "string",
                            "linkedin": "string"
                        },
                        "skills": "array of strings",
                        "experience": "array of experience objects",
                        "education": "array of education objects",
                        "certifications": "array of strings",
                        "target_role": "string"
                    }
                },
                "POST /api/v1/cv/rewrite": {
                    "description": "Rewrite existing CV for target role",
                    "body": {
                        "cv_text": "string (required)",
                        "target_role": "string (required)",
                        "optimization_focus": "string (ats|executive|creative)"
                    }
                }
            },
            "interview": {
                "POST /api/v1/interview/questions": {
                    "description": "Get interview questions",
                    "body": {
                        "job_title": "string (required)",
                        "question_type": "string (behavioral|technical|mixed)",
                        "difficulty": "string (easy|medium|hard)",
                        "count": "integer (default: 5)"
                    }
                },
                "POST /api/v1/interview/evaluate": {
                    "description": "Evaluate interview answer",
                    "body": {
                        "question": "string (required)",
                        "answer_text": "string (required if no audio)",
                        "job_title": "string",
                        "evaluation_criteria": "string (standard|technical|leadership)"
                    },
                    "multipart": {
                        "answer_audio": "audio file (mp3, wav, etc.)",
                        "question": "string (required)",
                        "job_title": "string",
                        "evaluation_criteria": "string"
                    }
                },
                "GET /api/v1/interview/tips/<job_title>?type=<interview_type>": {
                    "description": "Get interview preparation tips"
                }
            }
        }
    }
    return jsonify(docs), 200

# Root endpoint
@app.route("/", methods=["GET"])
def root():
    """Root endpoint"""
    return jsonify({
        "message": "Welcome to Career Hub MVP API",
        "version": "1.0.0",
        "docs": "/api/v1/docs",
        "health": "/health"
    }), 200

if __name__ == "__main__":
    logger.info(f"Starting Career Hub MVP API on {HOST}:{PORT}")
    app.run(host=HOST, port=PORT, debug=DEBUG)
