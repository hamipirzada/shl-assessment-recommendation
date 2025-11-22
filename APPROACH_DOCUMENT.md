# SHL Assessment Recommendation System - Approach Document

## 1. Problem Statement
Build an intelligent recommendation system that takes natural language queries or job descriptions and returns relevant SHL assessments from the product catalog.

## 2. Solution Architecture

### Data Pipeline
```
SHL Website -> Scraper -> JSON Storage -> Embeddings -> Vector Search -> Recommendations
```

**Components:**
1. **Data Ingestion** (`scraper.py`): Crawled 377 Individual Test Solutions from SHL's product catalog
2. **Storage**: JSON file (`shl_assessments.json`) containing assessment metadata (name, URL, test types, duration, remote/adaptive support)
3. **Embeddings**: Generated using Gemini's `text-embedding-004` model, stored in `assessment_embeddings.json`
4. **Recommendation Engine** (`recommendation_engine.py`): Combines semantic search with rule-based scoring
5. **API** (`app.py`): FastAPI application with `/health` and `/recommend` endpoints
6. **Frontend**: HTML/Bootstrap interface for testing

### Technology Stack
- **LLM Integration**: Google Gemini API (text-embedding-004 for embeddings)
- **Backend**: FastAPI, Python 3.x
- **Search**: Cosine similarity on embeddings + rule-based scoring
- **Web Scraping**: BeautifulSoup, requests

## 3. Recommendation Algorithm

### Multi-Stage Scoring System:
1. **Semantic Similarity** (Base Score): Cosine similarity between query embedding and assessment embeddings
2. **Skill Matching**: Boosts for matching technical skills (Java, Python, SQL, etc.)
3. **Role Detection**: Identifies role types (developer, analyst, sales, admin, executive)
4. **Test Type Matching**: Boosts for matching required test types (Ability & Aptitude, Personality & Behavior)
5. **Diversity Enforcement**: Ensures balanced mix of Knowledge & Skills (K) and Personality & Behavior (P) assessments

### Key Features:
- URL input handling: Extracts job description text from provided URLs
- Duration filtering: Penalizes assessments exceeding requested duration
- Experience level matching: Entry, mid, senior level detection

## 4. Performance Optimization Journey

### Initial Results (Without Gemini API):
- Mean Recall@10: **0.1589**
- Using simple keyword-based embeddings (fallback mode)

### After Gemini Embeddings:
- Mean Recall@10: **0.2333** (+47% improvement)
- Semantic understanding significantly improved

### After Algorithm Enhancements:
- Mean Recall@10: **0.2889** (+82% total improvement)

**Key Optimizations:**
1. Added role-based keyword boosts for domain-specific assessments
2. Improved soft skills detection (interpersonal, communication, leadership)
3. Added numerical/verbal assessment boosts for analytical roles
4. Enhanced test type detection (cognitive, personality, competencies)
5. Implemented diversity balancing to mix K and P type assessments

### Per-Query Performance:
| Query Type | Initial | Final |
|------------|---------|-------|
| Java Developer + Collaboration | 0.40 | 0.80 |
| COO Executive | 0.00 | 0.67 |
| Content Writer | 0.40 | 0.40 |
| Data Analyst | 0.40 | 0.20 |

## 5. Evaluation Methodology

### Metrics:
- **Mean Recall@10**: Primary metric measuring retrieval effectiveness
- Implemented in `evaluate.py` with URL normalization for fair comparison

### Limitations:
- 77.8% ground truth coverage (some expected URLs are Pre-packaged Job Solutions not in our scraped data)
- Maximum achievable recall limited by data coverage

## 6. API Specification

### Endpoints:
- `GET /health` - Returns `{"status": "healthy"}`
- `POST /recommend` - Accepts `{"query": "..."}`, returns up to 10 assessments

### Response Format:
```json
{
  "recommended_assessments": [
    {
      "url": "https://www.shl.com/...",
      "name": "Assessment Name",
      "adaptive_support": "Yes/No",
      "description": "...",
      "duration": 30,
      "remote_support": "Yes/No",
      "test_type": ["Knowledge & Skills"]
    }
  ]
}
```

## 7. Files Included
- `app.py` - FastAPI application
- `recommendation_engine.py` - Core recommendation logic
- `scraper.py` - SHL catalog scraper
- `evaluate.py` - Evaluation script
- `shl_assessments.json` - 377 scraped assessments
- `assessment_embeddings.json` - Pre-computed embeddings
- `predictions.csv` - Test set predictions
- `requirements.txt` - Python dependencies
- `templates/index.html` - Frontend UI

## 8. Future Improvements
1. Fine-tune embeddings on domain-specific data
2. Add re-ranking using LLM-based relevance scoring
3. Implement query expansion for better recall
4. Add user feedback loop for continuous improvement
