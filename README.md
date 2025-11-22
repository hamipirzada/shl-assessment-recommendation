# SHL Assessment Recommendation System

An intelligent recommendation system that suggests relevant SHL assessments based on job descriptions or natural language queries.

## Features

- **Natural Language Processing**: Understands job descriptions and queries
- **Semantic Search**: Uses Gemini embeddings for accurate matching
- **Balanced Recommendations**: Returns mix of Knowledge & Skills and Personality & Behavior assessments
- **URL Support**: Can extract job descriptions from URLs
- **RESTful API**: FastAPI-based endpoints

## API Endpoints

### Health Check
```
GET /health
Response: {"status": "healthy"}
```

### Get Recommendations
```
POST /recommend
Content-Type: application/json
Body: {"query": "Your job description or query"}
Response: {"recommended_assessments": [...]}
```

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd assignment

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Set environment variable
export GEMINI_API_KEY="your-api-key"

# Run the server
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Files

- `app.py` - FastAPI application
- `recommendation_engine.py` - Core recommendation logic
- `scraper.py` - SHL catalog scraper
- `evaluate.py` - Evaluation script (Mean Recall@10)
- `shl_assessments.json` - 377 scraped assessments
- `assessment_embeddings.json` - Pre-computed embeddings
- `predictions.csv` - Test set predictions
- `APPROACH_DOCUMENT.md` - Detailed approach documentation

## Performance

- **Mean Recall@10**: 0.2889 on training set
- **Assessments**: 377 Individual Test Solutions
- **Test Predictions**: 90 rows (9 queries x 10 recommendations)

## Technology Stack

- Python 3.11+
- FastAPI
- Google Gemini API (text-embedding-004)
- scikit-learn (cosine similarity)
- BeautifulSoup (web scraping)
