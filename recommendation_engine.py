"""
SHL Assessment Recommendation Engine
Uses embeddings and Gemini LLM for intelligent assessment recommendations
"""

import json
import os
import re
import numpy as np
from typing import List, Dict, Optional
import requests
from bs4 import BeautifulSoup
import google.generativeai as genai
from sklearn.metrics.pairwise import cosine_similarity
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', '')
ASSESSMENTS_FILE = 'shl_assessments.json'
EMBEDDINGS_FILE = 'assessment_embeddings.json'

# Test type mapping
TEST_TYPE_MAP = {
    'A': 'Ability & Aptitude',
    'B': 'Biodata & Situational Judgement',
    'C': 'Competencies',
    'D': 'Development & 360',
    'E': 'Assessment Exercises',
    'K': 'Knowledge & Skills',
    'P': 'Personality & Behavior',
    'S': 'Simulations'
}

class AssessmentRecommender:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or GEMINI_API_KEY
        self.assessments = []
        self.embeddings = None
        self.embedding_model = None

        # Configure Gemini
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel('gemini-1.5-flash')
        else:
            self.model = None
            logger.warning("No Gemini API key provided. LLM features will be limited.")

        self._load_assessments()
        self._load_or_create_embeddings()

    def _load_assessments(self):
        """Load scraped assessments from JSON file"""
        try:
            with open(ASSESSMENTS_FILE, 'r', encoding='utf-8') as f:
                self.assessments = json.load(f)
            logger.info(f"Loaded {len(self.assessments)} assessments")
        except FileNotFoundError:
            logger.error(f"Assessments file not found: {ASSESSMENTS_FILE}")
            self.assessments = []

    def _fetch_assessment_description(self, url: str) -> str:
        """Fetch description from assessment detail page"""
        try:
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            response = requests.get(url, headers=headers, timeout=15)
            soup = BeautifulSoup(response.text, 'lxml')

            # Try meta description first
            meta = soup.find('meta', attrs={'name': 'description'})
            if meta and meta.get('content'):
                return meta.get('content', '')

            # Fallback to page content
            main = soup.find('main') or soup.find('article')
            if main:
                p = main.find('p')
                if p:
                    return p.get_text(strip=True)

            return ''
        except Exception as e:
            logger.debug(f"Error fetching description from {url}: {e}")
            return ''

    def _create_assessment_text(self, assessment: Dict) -> str:
        """Create searchable text representation of an assessment"""
        parts = []

        # Name is crucial
        name = assessment.get('name', '')
        parts.append(f"Assessment: {name}")

        # Description if available
        desc = assessment.get('description', '')
        if desc:
            parts.append(f"Description: {desc}")

        # Test types are important for matching
        test_types = assessment.get('test_types', [])
        if test_types:
            parts.append(f"Test Types: {', '.join(test_types)}")

        # Add test type codes
        codes = assessment.get('test_type_codes', '')
        if codes:
            parts.append(f"Categories: {codes}")

        # Remote and adaptive support
        if assessment.get('remote_support') == 'Yes':
            parts.append("Supports remote testing")
        if assessment.get('adaptive_support') == 'Yes':
            parts.append("Adaptive/IRT enabled")

        # Duration if available
        duration = assessment.get('duration')
        if duration:
            parts.append(f"Duration: {duration} minutes")

        return ' | '.join(parts)

    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for a text using Gemini"""
        if not self.api_key:
            # Fallback: simple TF-IDF-like embedding
            return self._simple_embedding(text)

        try:
            result = genai.embed_content(
                model="models/text-embedding-004",
                content=text
            )
            return result['embedding']
        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            return self._simple_embedding(text)

    def _simple_embedding(self, text: str) -> List[float]:
        """Fallback simple embedding using keyword matching"""
        # Define key terms and their categories
        keywords = {
            # Programming languages
            'java': 0, 'python': 1, 'javascript': 2, 'sql': 3, 'c++': 4, 'c#': 5,
            'ruby': 6, 'php': 7, 'golang': 8, 'rust': 9, 'swift': 10, 'kotlin': 11,
            # Technical skills
            'programming': 12, 'coding': 13, 'software': 14, 'developer': 15,
            'engineer': 16, 'technical': 17, 'database': 18, 'web': 19, 'api': 20,
            # Soft skills
            'communication': 21, 'leadership': 22, 'teamwork': 23, 'collaboration': 24,
            'management': 25, 'problem-solving': 26, 'critical thinking': 27,
            # Roles
            'sales': 28, 'marketing': 29, 'analyst': 30, 'manager': 31, 'admin': 32,
            'executive': 33, 'consultant': 34, 'customer service': 35,
            # Assessment types
            'cognitive': 36, 'personality': 37, 'aptitude': 38, 'behavioral': 39,
            'situational': 40, 'knowledge': 41, 'skills': 42, 'competencies': 43,
            # Experience levels
            'entry': 44, 'junior': 45, 'mid': 46, 'senior': 47, 'graduate': 48,
            # Other
            'english': 49, 'verbal': 50, 'numerical': 51, 'reasoning': 52,
            'inductive': 53, 'deductive': 54, 'mechanical': 55, 'spatial': 56,
        }

        embedding = [0.0] * 64
        text_lower = text.lower()

        for keyword, idx in keywords.items():
            if keyword in text_lower:
                embedding[idx] = 1.0

        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = [e / norm for e in embedding]

        return embedding

    def _load_or_create_embeddings(self):
        """Load existing embeddings or create new ones"""
        try:
            with open(EMBEDDINGS_FILE, 'r') as f:
                data = json.load(f)
                self.embeddings = np.array(data['embeddings'])
                logger.info(f"Loaded {len(self.embeddings)} embeddings")
                return
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            logger.info("Creating new embeddings...")

        self._create_embeddings()

    def _create_embeddings(self):
        """Create embeddings for all assessments"""
        embeddings = []

        for i, assessment in enumerate(self.assessments):
            if i % 50 == 0:
                logger.info(f"Creating embeddings: {i}/{len(self.assessments)}")

            text = self._create_assessment_text(assessment)
            embedding = self._get_embedding(text)
            embeddings.append(embedding)

        self.embeddings = np.array(embeddings)

        # Save embeddings and updated assessments
        with open(EMBEDDINGS_FILE, 'w') as f:
            json.dump({'embeddings': self.embeddings.tolist()}, f)

        with open(ASSESSMENTS_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.assessments, f, indent=2, ensure_ascii=False)

        logger.info(f"Created and saved {len(self.embeddings)} embeddings")

    def _extract_requirements(self, query: str) -> Dict:
        """Extract requirements from query using LLM or rules"""
        requirements = {
            'skills': [],
            'role': None,
            'duration_max': None,
            'test_types_needed': [],
            'experience_level': None
        }

        query_lower = query.lower()

        # Extract duration constraints
        duration_match = re.search(r'(\d+)\s*(?:minutes?|mins?)', query_lower)
        if duration_match:
            requirements['duration_max'] = int(duration_match.group(1))

        # Extract programming languages/technical skills
        tech_skills = ['java', 'python', 'javascript', 'sql', 'c++', 'c#', 'ruby',
                      'php', 'golang', 'rust', 'swift', 'kotlin', 'react', 'angular',
                      'node', 'aws', 'azure', 'docker', 'kubernetes', 'machine learning',
                      'data science', 'ai', 'ml', 'nlp', 'excel', 'tableau', 'power bi']
        for skill in tech_skills:
            if skill in query_lower:
                requirements['skills'].append(skill)

        # Extract soft skills indicators
        soft_indicators = ['collaborate', 'communication', 'team', 'leadership',
                         'stakeholder', 'business', 'interpersonal', 'presentation',
                         'external teams', 'client', 'customer']
        for indicator in soft_indicators:
            if indicator in query_lower:
                requirements['test_types_needed'].append('Personality & Behavior')
                requirements['skills'].append('interpersonal')
                break

        # English/verbal requirements
        english_indicators = ['english', 'written', 'verbal', 'communication', 'content writer',
                             'writer', 'seo', 'marketing', 'radio']
        for indicator in english_indicators:
            if indicator in query_lower:
                requirements['skills'].append('english')
                break

        # Numerical requirements
        numerical_indicators = ['numerical', 'calculation', 'data', 'financial', 'bank', 'analyst',
                               'accounting', 'numbers', 'quantitative']
        for indicator in numerical_indicators:
            if indicator in query_lower:
                requirements['skills'].append('numerical')
                requirements['test_types_needed'].append('Ability & Aptitude')
                break

        # Extract role types
        roles = {
            'developer': ['developer', 'programmer', 'engineer', 'coding', 'software'],
            'analyst': ['analyst', 'analysis', 'data analyst', 'business analyst'],
            'sales': ['sales', 'selling', 'account manager', 'business development'],
            'admin': ['admin', 'administrative', 'assistant', 'clerk', 'bank'],
            'manager': ['manager', 'management', 'lead', 'supervisor', 'product manager'],
            'executive': ['executive', 'director', 'coo', 'ceo', 'cfo', 'chief', 'vp'],
            'consultant': ['consultant', 'consulting', 'advisory'],
            'marketing': ['marketing', 'brand', 'content', 'seo', 'digital marketing', 'writer'],
            'customer service': ['customer service', 'support', 'help desk', 'customer support'],
            'finance': ['finance', 'financial', 'accounting', 'accountant', 'banking'],
            'hr': ['hr', 'human resources', 'recruiter', 'talent'],
            'research': ['research', 'researcher', 'scientist', 'r&d']
        }
        for role, keywords in roles.items():
            for kw in keywords:
                if kw in query_lower:
                    requirements['role'] = role
                    break

        # Detect if cognitive tests are needed
        cognitive_indicators = ['cognitive', 'aptitude', 'reasoning', 'numerical',
                               'verbal', 'logical', 'problem solving', 'iq', 'analytical',
                               'critical thinking', 'inductive', 'deductive', 'verification']
        for indicator in cognitive_indicators:
            if indicator in query_lower:
                requirements['test_types_needed'].append('Ability & Aptitude')
                break

        # Detect if personality tests are needed
        personality_indicators = ['personality', 'behavioral', 'trait', 'culture fit',
                                 'cultural', 'character', 'attitude', 'opq', 'behavior',
                                 'interpersonal', 'soft skills']
        for indicator in personality_indicators:
            if indicator in query_lower:
                requirements['test_types_needed'].append('Personality & Behavior')
                break

        # Detect leadership needs
        leadership_indicators = ['coo', 'ceo', 'cfo', 'director', 'executive', 'vp',
                                'vice president', 'chief', 'leadership', 'leader']
        for indicator in leadership_indicators:
            if indicator in query_lower:
                requirements['test_types_needed'].append('Competencies')
                break

        # Experience level
        if any(x in query_lower for x in ['graduate', 'fresher', 'entry', 'junior', 'new grad']):
            requirements['experience_level'] = 'entry'
        elif any(x in query_lower for x in ['senior', 'experienced', '5 year', '5+ year']):
            requirements['experience_level'] = 'senior'
        elif any(x in query_lower for x in ['mid', 'intermediate', '2-3 year', '3-5 year']):
            requirements['experience_level'] = 'mid'

        return requirements

    def _score_assessment(self, assessment: Dict, query_embedding: List[float],
                         requirements: Dict) -> float:
        """Score an assessment based on similarity and requirements"""
        idx = self.assessments.index(assessment)

        # Base score from embedding similarity
        if self.embeddings is not None and len(self.embeddings) > idx:
            similarity = cosine_similarity(
                [query_embedding],
                [self.embeddings[idx]]
            )[0][0]
        else:
            similarity = 0.5

        score = similarity

        # Boost based on test type match
        assessment_types = assessment.get('test_types', [])
        needed_types = requirements.get('test_types_needed', [])

        for needed in needed_types:
            if needed in assessment_types:
                score += 0.15

        # Boost for skill match in name/description
        name_lower = assessment.get('name', '').lower()
        desc_lower = assessment.get('description', '').lower()
        url_lower = assessment.get('url', '').lower()

        for skill in requirements.get('skills', []):
            skill_l = skill.lower()
            if skill_l in name_lower:
                score += 0.25
            elif skill_l in desc_lower:
                score += 0.1
            elif skill_l in url_lower:
                score += 0.15

        # Boost for interpersonal/communication assessments
        if 'interpersonal' in requirements.get('skills', []):
            if any(x in name_lower for x in ['interpersonal', 'communication', 'opq']):
                score += 0.3

        # Boost for English/verbal assessments
        if 'english' in requirements.get('skills', []):
            if any(x in name_lower for x in ['english', 'verbal', 'written', 'writex']):
                score += 0.3

        # Boost for numerical assessments
        if 'numerical' in requirements.get('skills', []):
            if any(x in name_lower for x in ['numerical', 'verify', 'calculation', 'financial']):
                score += 0.3

        # Boost for verify assessments (general ability tests)
        if 'Ability & Aptitude' in requirements.get('test_types_needed', []):
            if 'verify' in name_lower or 'inductive' in name_lower or 'reasoning' in name_lower:
                score += 0.2

        # Duration filter (penalty if exceeds)
        max_duration = requirements.get('duration_max')
        if max_duration:
            assessment_duration = assessment.get('duration', 30)  # Default 30 min
            if assessment_duration and assessment_duration > max_duration:
                score -= 0.2

        # Role-based keyword boosts
        role = requirements.get('role')
        role_keywords = {
            'developer': ['java', 'python', 'programming', 'coding', 'software', 'developer'],
            'analyst': ['analyst', 'analysis', 'data', 'sql', 'excel', 'tableau'],
            'sales': ['sales', 'selling', 'business', 'communication', 'entry-level-sales'],
            'admin': ['administrative', 'admin', 'clerical', 'data entry', 'assistant', 'bank'],
            'manager': ['manager', 'leadership', 'management', 'supervisor'],
            'executive': ['executive', 'leadership', 'strategic', 'director', 'enterprise'],
            'marketing': ['marketing', 'content', 'seo', 'digital', 'brand', 'writer', 'english'],
            'customer service': ['customer', 'service', 'support', 'communication'],
            'finance': ['financial', 'accounting', 'bank', 'numerical'],
            'consultant': ['consultant', 'professional', 'business']
        }
        if role and role in role_keywords:
            for kw in role_keywords[role]:
                if kw in name_lower:
                    score += 0.2
                    break

        # Boost for experience level match
        exp_level = requirements.get('experience_level')
        if exp_level:
            if exp_level == 'entry' and any(x in name_lower for x in ['entry', 'graduate', 'basic', 'fundamental']):
                score += 0.15
            elif exp_level == 'senior' and any(x in name_lower for x in ['senior', 'advanced', 'expert', 'professional']):
                score += 0.15

        return min(score, 1.0)  # Cap at 1.0

    def recommend(self, query: str, max_results: int = 10) -> List[Dict]:
        """
        Get assessment recommendations for a query

        Args:
            query: Natural language query or job description
            max_results: Maximum number of recommendations (5-10)

        Returns:
            List of recommended assessments with scores
        """
        if not self.assessments:
            logger.error("No assessments loaded")
            return []

        max_results = min(max(max_results, 1), 10)  # Ensure 1-10 range

        # Extract requirements from query
        requirements = self._extract_requirements(query)
        logger.info(f"Extracted requirements: {requirements}")

        # Get query embedding
        query_embedding = self._get_embedding(query)

        # Score all assessments
        scored_assessments = []
        for assessment in self.assessments:
            score = self._score_assessment(assessment, query_embedding, requirements)
            scored_assessments.append({
                'assessment': assessment,
                'score': score
            })

        # Sort by score
        scored_assessments.sort(key=lambda x: x['score'], reverse=True)

        # Get diverse results (balance test types if query requires multiple domains)
        results = []
        test_type_counts = {}

        for item in scored_assessments:
            if len(results) >= max_results:
                break

            assessment = item['assessment']
            types = assessment.get('test_types', [])

            # Add diversity: limit same test type
            primary_type = types[0] if types else 'Unknown'
            type_count = test_type_counts.get(primary_type, 0)

            # Allow up to 60% of one type, then prioritize diversity
            if type_count < max_results * 0.6 or len(results) < 3:
                results.append({
                    'url': assessment.get('url', ''),
                    'name': assessment.get('name', ''),
                    'adaptive_support': assessment.get('adaptive_support', 'No'),
                    'description': assessment.get('description', ''),
                    'duration': assessment.get('duration', None),
                    'remote_support': assessment.get('remote_support', 'No'),
                    'test_type': types,
                    'score': round(item['score'], 3)
                })
                test_type_counts[primary_type] = type_count + 1

        # Ensure minimum 5 results if possible
        if len(results) < 5 and len(scored_assessments) >= 5:
            for item in scored_assessments:
                if len(results) >= 5:
                    break
                assessment = item['assessment']
                url = assessment.get('url', '')
                if not any(r['url'] == url for r in results):
                    results.append({
                        'url': url,
                        'name': assessment.get('name', ''),
                        'adaptive_support': assessment.get('adaptive_support', 'No'),
                        'description': assessment.get('description', ''),
                        'duration': assessment.get('duration', None),
                        'remote_support': assessment.get('remote_support', 'No'),
                        'test_type': assessment.get('test_types', []),
                        'score': round(item['score'], 3)
                    })

        return results


# Global instance
_recommender = None

def get_recommender(api_key: str = None) -> AssessmentRecommender:
    """Get or create the global recommender instance"""
    global _recommender
    if _recommender is None:
        _recommender = AssessmentRecommender(api_key)
    return _recommender


if __name__ == "__main__":
    # Test the recommender
    recommender = AssessmentRecommender()

    test_queries = [
        "I am hiring for Java developers who can also collaborate effectively with my business teams.",
        "Looking to hire mid-level professionals who are proficient in Python, SQL and JavaScript.",
        "I want to hire new graduates for a sales role in my company.",
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query[:80]}...")
        print("="*60)

        recommendations = recommender.recommend(query, max_results=5)

        for i, rec in enumerate(recommendations, 1):
            print(f"\n{i}. {rec['name']}")
            print(f"   URL: {rec['url']}")
            print(f"   Types: {', '.join(rec['test_type'])}")
            print(f"   Score: {rec['score']}")
