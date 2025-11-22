"""
SHL Assessment Recommendation API
FastAPI application with /health and /recommend endpoints
"""

import os
import re
import json
import logging
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import requests
from bs4 import BeautifulSoup
from pathlib import Path

# Import the recommendation engine
from recommendation_engine import get_recommender, AssessmentRecommender

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="SHL Assessment Recommendation API",
    description="API for recommending SHL assessments based on job descriptions or queries",
    version="1.0.0"
)

# Add CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class RecommendRequest(BaseModel):
    query: str = Field(..., description="Job description or natural language query")

class AssessmentResponse(BaseModel):
    url: str = Field(..., description="Valid URL to the assessment resource")
    name: str = Field(..., description="Name of the assessment")
    adaptive_support: str = Field(..., description="Yes or No for adaptive testing support")
    description: str = Field("", description="Detailed description of the assessment")
    duration: Optional[int] = Field(None, description="Duration in minutes")
    remote_support: str = Field(..., description="Yes or No for remote testing support")
    test_type: List[str] = Field(..., description="Categories or types of the assessment")

class RecommendResponse(BaseModel):
    recommended_assessments: List[AssessmentResponse]

class HealthResponse(BaseModel):
    status: str

# Global recommender instance
recommender: Optional[AssessmentRecommender] = None

def get_or_create_recommender():
    """Get or create the recommender instance"""
    global recommender
    if recommender is None:
        api_key = os.environ.get('GEMINI_API_KEY', '')
        recommender = get_recommender(api_key)
    return recommender

def extract_text_from_url(url: str) -> str:
    """Fetch and extract text content from a URL"""
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'lxml')

        # Remove script and style elements
        for element in soup(['script', 'style', 'nav', 'footer', 'header']):
            element.decompose()

        # Get text content
        text = soup.get_text(separator=' ', strip=True)

        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text)

        return text[:10000]  # Limit text length
    except Exception as e:
        logger.error(f"Error extracting text from URL: {e}")
        return ""

def detect_and_process_url(query: str) -> str:
    """Detect if query contains a URL and extract its content"""
    # URL pattern
    url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
    urls = re.findall(url_pattern, query)

    if urls:
        # Extract text from the first URL found
        url_text = extract_text_from_url(urls[0])
        if url_text:
            # Combine URL content with the original query (minus the URL)
            query_without_url = re.sub(url_pattern, '', query).strip()
            return f"{query_without_url}\n\nJob Description Content:\n{url_text}"

    return query

@app.on_event("startup")
async def startup_event():
    """Initialize the recommender on startup"""
    logger.info("Starting SHL Assessment Recommendation API...")
    get_or_create_recommender()
    logger.info("Recommender initialized successfully")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health Check Endpoint

    Returns the health status of the API.
    """
    return {"status": "healthy"}

@app.post("/recommend", response_model=RecommendResponse)
async def recommend_assessments(request: RecommendRequest):
    """
    Assessment Recommendation Endpoint

    Accepts a job description or natural language query and returns
    recommended relevant assessments (minimum 1, maximum 10).

    Args:
        request: RecommendRequest containing the query string

    Returns:
        RecommendResponse with list of recommended assessments
    """
    try:
        rec = get_or_create_recommender()

        if not rec.assessments:
            raise HTTPException(status_code=500, detail="No assessments loaded")

        # Process the query (handle URLs if present)
        processed_query = detect_and_process_url(request.query)

        # Get recommendations
        recommendations = rec.recommend(processed_query, max_results=10)

        if not recommendations:
            raise HTTPException(status_code=404, detail="No matching assessments found")

        # Format response according to API spec
        response_assessments = []
        for rec_item in recommendations:
            response_assessments.append(AssessmentResponse(
                url=rec_item['url'],
                name=rec_item['name'],
                adaptive_support=rec_item.get('adaptive_support', 'No'),
                description=rec_item.get('description', ''),
                duration=rec_item.get('duration'),
                remote_support=rec_item.get('remote_support', 'No'),
                test_type=rec_item.get('test_type', [])
            ))

        return RecommendResponse(recommended_assessments=response_assessments)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing recommendation request: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Alternative endpoint with GET method for simple queries
@app.get("/recommend")
async def recommend_assessments_get(query: str):
    """
    Alternative GET endpoint for simple queries

    Args:
        query: Query string parameter

    Returns:
        Same as POST /recommend
    """
    return await recommend_assessments(RecommendRequest(query=query))

# Serve the frontend
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main frontend page"""
    template_path = Path(__file__).parent / "templates" / "index.html"
    if template_path.exists():
        return template_path.read_text()
    return """
    <html>
        <head><title>SHL Recommender</title></head>
        <body>
            <h1>SHL Assessment Recommendation System</h1>
            <p>API is running. Use POST /recommend endpoint.</p>
        </body>
    </html>
    """

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
