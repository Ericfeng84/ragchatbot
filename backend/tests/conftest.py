"""
Pytest configuration and shared fixtures for the RAG chatbot tests.
"""

import pytest
import sys
import os

# Add the backend directory to the Python path so we can import modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

@pytest.fixture
def sample_course_data():
    """Sample course data for testing."""
    return {
        "title": "Introduction to Python Programming",
        "instructor": "Dr. Smith",
        "course_link": "https://example.com/python-course",
        "lessons": [
            {"lesson_number": 1, "title": "Getting Started", "lesson_link": "https://example.com/lesson1"},
            {"lesson_number": 2, "title": "Variables and Data Types", "lesson_link": "https://example.com/lesson2"}
        ]
    }

@pytest.fixture
def sample_course_chunks():
    """Sample course chunks for testing."""
    return [
        {
            "content": "Python is a high-level programming language.",
            "course_title": "Introduction to Python Programming",
            "lesson_number": 1,
            "chunk_index": 0
        },
        {
            "content": "Variables in Python are used to store data values.",
            "course_title": "Introduction to Python Programming",
            "lesson_number": 2,
            "chunk_index": 1
        }
    ]

@pytest.fixture
def sample_search_results():
    """Sample search results for testing."""
    return {
        "documents": [
            "Python is a high-level programming language.",
            "Variables in Python are used to store data values."
        ],
        "metadatas": [
            {"course_title": "Introduction to Python Programming", "lesson_number": 1},
            {"course_title": "Introduction to Python Programming", "lesson_number": 2}
        ],
        "distances": [0.1, 0.2]
    }