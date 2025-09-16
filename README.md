# Career Hub MVP API

A comprehensive Flask-based API for career development, featuring AI-powered career advice, CV generation/optimization, and interview preparation assistance.

## Features

### 1. Career Coach
- **Career Overview**: Generate personalized career advice based on job title, skills, and work history
- **Career Insights**: Get quick insights about specific job roles including salary ranges and progression paths
- **Vector Search**: Uses ChromaDB to store and retrieve relevant career advice for better context

### 2. CV Helper
- **CV Generation**: Create professional CVs from scratch with AI assistance
- **CV Rewriting**: Optimize existing CVs for specific target roles
- **ATS Optimization**: Ensure CVs are ATS-friendly with proper keyword optimization
- **Multiple Formats**: Support for different optimization focuses (ATS, Executive, Creative)

### 3. Interview Assistant
- **Question Generation**: Get tailored interview questions for specific job roles
- **Answer Evaluation**: Evaluate interview answers with detailed feedback
- **Voice Support**: Transcribe and evaluate audio answers using OpenAI Whisper
- **Interview Tips**: Get role-specific interview preparation tips

## Tech Stack

- **Flask**: Web framework
- **LangChain**: For structured prompts and chain operations
- **OpenAI**: GPT-4 for text generation and Whisper for audio transcription
- **ChromaDB**: Vector database for semantic search and context storage
- **Pydantic**: Data validation and serialization

## Setup

### Prerequisites

- Python 3.8+
- OpenAI API key

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd career_hub_mvp
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your-openai-api-key-here
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
WHISPER_MODEL=whisper-1
CHROMADB_PATH=./chroma_db
DEBUG=True
HOST=0.0.0.0
PORT=5000
MAX_TOKENS=1000
TEMPERATURE=0.7
```

5. Run the application:
```bash
python app.py
```

The API will be available at `http://localhost:5000`

## API Documentation

### Base URL
```
http://localhost:5000/api/v1
```

### Endpoints

#### Career Coach

**Generate Career Overview**
```http
POST /career/overview
Content-Type: application/json

{
  "job_title": "Software Engineer",
  "skills": ["Python", "JavaScript", "React"],
  "job_history": ["Junior Developer at XYZ", "Intern at ABC"]
}
```

**Get Career Insights**
```http
GET /career/insights/Software%20Engineer
```

#### CV Helper

**Generate CV**
```http
POST /cv/generate
Content-Type: application/json

{
  "personal_info": {
    "name": "John Doe",
    "email": "john@example.com",
    "phone": "+1234567890",
    "location": "New York, NY",
    "linkedin": "linkedin.com/in/johndoe"
  },
  "skills": ["Python", "Machine Learning", "Data Analysis"],
  "experience": [
    {
      "title": "Data Scientist",
      "company": "Tech Corp",
      "duration": "2020-2023",
      "description": "Led data analysis projects..."
    }
  ],
  "education": [
    {
      "degree": "BS Computer Science",
      "institution": "University XYZ",
      "year": "2020"
    }
  ],
  "certifications": ["AWS Certified", "Google Cloud Professional"],
  "target_role": "Senior Data Scientist"
}
```

**Rewrite CV**
```http
POST /cv/rewrite
Content-Type: application/json

{
  "cv_text": "Current CV content...",
  "target_role": "Machine Learning Engineer",
  "optimization_focus": "ats"  // Options: ats, executive, creative
}
```

#### Interview Assistant

**Get Interview Questions**
```http
POST /interview/questions
Content-Type: application/json

{
  "job_title": "Software Engineer",
  "question_type": "mixed",  // Options: behavioral, technical, mixed
  "difficulty": "medium",    // Options: easy, medium, hard
  "count": 5
}
```

**Evaluate Text Answer**
```http
POST /interview/evaluate
Content-Type: application/json

{
  "question": "Tell me about a challenging project you worked on",
  "answer_text": "In my previous role...",
  "job_title": "Software Engineer",
  "evaluation_criteria": "standard"  // Options: standard, technical, leadership
}
```

**Evaluate Audio Answer**
```http
POST /interview/evaluate
Content-Type: multipart/form-data

Form fields:
- answer_audio: (audio file)
- question: "Tell me about yourself"
- job_title: "Software Engineer"
- evaluation_criteria: "standard"
```

**Get Interview Tips**
```http
GET /interview/tips/Software%20Engineer?type=technical
```

### Response Format

All endpoints return JSON responses with the following structure:

**Success Response:**
```json
{
  "success": true,
  "data": {
    // Response data specific to endpoint
  }
}
```

**Error Response:**
```json
{
  "success": false,
  "error": "Error message description"
}
```

## Features in Detail

### ChromaDB Integration
- Stores career advice, CV templates, and interview Q&As
- Uses OpenAI embeddings for semantic search
- Retrieves relevant context to improve AI responses

### LangChain Integration
- Structured prompt templates for consistent outputs
- Chain operations for complex workflows
- Better prompt management and versioning

### Audio Support
- Supports multiple audio formats (mp3, wav, m4a, etc.)
- File size limit: 25MB
- Automatic transcription with timestamps
- Speech metrics analysis (words per minute, duration)

### Error Handling
- Comprehensive error handling with proper HTTP status codes
- Input validation for all endpoints
- Detailed error messages for debugging
- Logging for monitoring and troubleshooting

## Development

### Project Structure
```
career_hub_mvp/
├── app.py              # Main Flask application
├── config.py           # Configuration settings
├── requirements.txt    # Python dependencies
├── README.md          # This file
└── services/          # Service modules
    ├── __init__.py
    ├── career_service.py   # Career advice logic
    ├── cv_service.py       # CV generation/rewriting
    ├── db.py              # ChromaDB operations
    ├── interview_service.py # Interview assistance
    ├── llm.py             # LLM interactions
    └── whisper_service.py  # Audio transcription
```

### Testing the API

You can test the API using curl, Postman, or any HTTP client:

```bash
# Health check
curl http://localhost:5000/health

# Get API documentation
curl http://localhost:5000/api/v1/docs

# Generate career advice
curl -X POST http://localhost:5000/api/v1/career/overview \
  -H "Content-Type: application/json" \
  -d '{
    "job_title": "Software Engineer",
    "skills": ["Python", "JavaScript"],
    "job_history": ["Junior Developer"]
  }'
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| OPENAI_API_KEY | OpenAI API key | Required |
| OPENAI_MODEL | GPT model to use | gpt-4o-mini |
| OPENAI_EMBEDDING_MODEL | Embedding model | text-embedding-3-small |
| WHISPER_MODEL | Whisper model | whisper-1 |
| CHROMADB_PATH | ChromaDB storage path | ./chroma_db |
| DEBUG | Flask debug mode | True |
| HOST | Server host | 0.0.0.0 |
| PORT | Server port | 5000 |
| MAX_TOKENS | Max tokens for LLM | 1000 |
| TEMPERATURE | LLM temperature | 0.7 |

## Future Enhancements

- [ ] Add authentication and user management
- [ ] Implement rate limiting
- [ ] Add support for multiple languages
- [ ] Create a web UI frontend
- [ ] Add more interview question types
- [ ] Implement CV export to PDF/DOCX
- [ ] Add job market data integration
- [ ] Implement conversation memory for multi-turn interactions

## License

This project is licensed under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
