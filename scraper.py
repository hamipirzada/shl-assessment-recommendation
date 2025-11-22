"""
SHL Product Catalog Scraper
Scrapes Individual Test Solutions from https://www.shl.com/solutions/products/product-catalog/
"""

import requests
from bs4 import BeautifulSoup
import json
import time
import re
from urllib.parse import urljoin
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_URL = "https://www.shl.com/solutions/products/product-catalog/"

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.9',
}

# Test type mapping based on assignment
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

def get_catalog_page(start=0):
    """Fetch a single page of the catalog"""
    params = {'start': start}
    try:
        response = requests.get(BASE_URL, params=params, headers=HEADERS, timeout=30)
        response.raise_for_status()
        return response.text
    except requests.RequestException as e:
        logger.error(f"Error fetching page at start={start}: {e}")
        return None

def parse_test_types(type_code):
    """Parse test type codes to full names"""
    types = []
    for char in type_code.upper():
        if char in TEST_TYPE_MAP:
            types.append(TEST_TYPE_MAP[char])
    return types if types else [type_code]

def parse_catalog_page(html):
    """Parse the catalog page HTML to extract Individual Test Solutions"""
    soup = BeautifulSoup(html, 'lxml')
    assessments = []

    # Find the Individual Test Solutions table (second table)
    tables = soup.find_all('table')
    individual_table = None

    for table in tables:
        first_row = table.find('tr')
        if first_row and 'Individual Test' in first_row.get_text():
            individual_table = table
            break

    if not individual_table:
        logger.warning("Individual Test Solutions table not found")
        return assessments

    rows = individual_table.find_all('tr')[1:]  # Skip header row

    for row in rows:
        cells = row.find_all('td')
        if len(cells) >= 4:
            assessment = {}

            # Cell 0: Name with link
            name_cell = cells[0]
            link = name_cell.find('a')
            if link:
                assessment['name'] = link.get_text(strip=True)
                href = link.get('href', '')
                assessment['url'] = urljoin("https://www.shl.com", href) if href else ''

            # Cell 1: Remote Testing (checkmark or empty)
            remote_cell = cells[1]
            # Check for checkmark character or any indicator
            has_check = remote_cell.find('span', class_=lambda x: x and ('catalogue__circle' in x or 'check' in x.lower()) if x else False)
            assessment['remote_support'] = 'Yes' if has_check else 'No'

            # Cell 2: Adaptive/IRT
            adaptive_cell = cells[2]
            has_check = adaptive_cell.find('span', class_=lambda x: x and ('catalogue__circle' in x or 'check' in x.lower()) if x else False)
            assessment['adaptive_support'] = 'Yes' if has_check else 'No'

            # Cell 3: Test Type (e.g., "K", "KP", "CPAB")
            type_cell = cells[3]
            type_text = type_cell.get_text(strip=True)
            assessment['test_type_codes'] = type_text
            assessment['test_types'] = parse_test_types(type_text)

            if assessment.get('name') and assessment.get('url'):
                assessments.append(assessment)

    return assessments

def get_assessment_details(url):
    """Fetch detailed information for a single assessment"""
    try:
        response = requests.get(url, headers=HEADERS, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'lxml')

        details = {}

        # Get description from meta or main content
        meta_desc = soup.find('meta', attrs={'name': 'description'})
        if meta_desc:
            details['description'] = meta_desc.get('content', '')

        # Look for description in page content
        content_areas = soup.find_all(['div', 'section', 'p'], class_=lambda x: x and ('description' in x.lower() or 'content' in x.lower() or 'intro' in x.lower()) if x else False)
        for area in content_areas:
            text = area.get_text(strip=True)
            if len(text) > 50:
                details['description'] = text
                break

        # Find duration if mentioned
        page_text = soup.get_text()
        duration_match = re.search(r'(\d+)\s*(?:minutes?|mins?)', page_text, re.I)
        if duration_match:
            details['duration'] = int(duration_match.group(1))

        # Look for specific metadata sections
        meta_sections = soup.find_all(['dt', 'th', 'strong', 'b'])
        for section in meta_sections:
            text = section.get_text(strip=True).lower()
            next_elem = section.find_next(['dd', 'td', 'span', 'p'])
            if next_elem:
                value = next_elem.get_text(strip=True)
                if 'duration' in text or 'time' in text:
                    nums = re.findall(r'\d+', value)
                    if nums:
                        details['duration'] = int(nums[0])
                elif 'language' in text:
                    details['languages'] = value

        return details

    except requests.RequestException as e:
        logger.error(f"Error fetching details from {url}: {e}")
        return {}

def scrape_all_assessments(fetch_details=False):
    """Main function to scrape all Individual Test Solutions"""
    all_assessments = []
    start = 0
    page_size = 12
    max_start = 500  # Safety limit

    logger.info("Starting SHL Product Catalog scrape (Individual Test Solutions only)...")

    while start <= max_start:
        logger.info(f"Scraping page at start={start}...")
        html = get_catalog_page(start)

        if not html:
            logger.error(f"Failed to fetch page at start={start}")
            break

        assessments = parse_catalog_page(html)

        if not assessments:
            logger.info(f"No more assessments found at start={start}")
            break

        all_assessments.extend(assessments)
        logger.info(f"Found {len(assessments)} assessments. Total: {len(all_assessments)}")

        if len(assessments) < page_size:
            # Last page reached
            break

        start += page_size
        time.sleep(0.5)  # Be respectful to the server

    # Remove duplicates based on URL
    seen_urls = set()
    unique_assessments = []
    for assessment in all_assessments:
        url = assessment.get('url', '')
        if url and url not in seen_urls:
            seen_urls.add(url)
            unique_assessments.append(assessment)

    logger.info(f"Total unique Individual Test Solutions: {len(unique_assessments)}")

    # Optionally fetch detailed info for each assessment
    if fetch_details:
        logger.info("Fetching detailed information for each assessment...")
        for i, assessment in enumerate(unique_assessments):
            if i % 50 == 0:
                logger.info(f"Processing details: {i}/{len(unique_assessments)}")

            details = get_assessment_details(assessment['url'])
            assessment.update(details)
            time.sleep(0.3)

    return unique_assessments

def save_assessments(assessments, filename='shl_assessments.json'):
    """Save scraped assessments to JSON file"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(assessments, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved {len(assessments)} assessments to {filename}")

if __name__ == "__main__":
    # Scrape without detailed fetch for speed (can enable later)
    assessments = scrape_all_assessments(fetch_details=False)
    save_assessments(assessments)

    # Print summary
    print(f"\nTotal Individual Test Solutions scraped: {len(assessments)}")
    if assessments:
        print("\nSample assessment:")
        print(json.dumps(assessments[0], indent=2))

        # Count by test type
        type_counts = {}
        for a in assessments:
            for t in a.get('test_types', []):
                type_counts[t] = type_counts.get(t, 0) + 1
        print("\nAssessments by Test Type:")
        for t, count in sorted(type_counts.items()):
            print(f"  {t}: {count}")
