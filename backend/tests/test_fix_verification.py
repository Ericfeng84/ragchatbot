"""
Test to verify the fix for the 'query failed' issue.
"""

import pytest
import os
import tempfile
from unittest.mock import patch, Mock

# Import the classes we're testing
from rag_system import RAGSystem
from config import config


class TestFixVerification:
    """Test to verify the fix for the 'query failed' issue"""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create a temporary directory for test data
        self.temp_dir = tempfile.mkdtemp()
        self.test_chroma_path = os.path.join(self.temp_dir, "test_chroma_db")
        
        # Create a test config with fixed MAX_RESULTS
        self.test_config = config
        self.test_config.CHROMA_PATH = self.test_chroma_path
        self.test_config.MAX_RESULTS = 5  # Fixed value
        
        # Create RAG system with real components but mocked API
        with patch('rag_system.AIGenerator') as mock_ai_gen:
            # Mock the AI generator to avoid real API calls
            self.mock_ai_generator = Mock()
            mock_ai_gen.return_value = self.mock_ai_generator
            self.rag_system = RAGSystem(self.test_config)
    
    def create_test_course_file(self, filename, content):
        """Create a test course file."""
        file_path = os.path.join(self.temp_dir, filename)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return file_path
    
    def test_fixed_max_results_config(self):
        """Test that the MAX_RESULTS config fix works."""
        # Verify the config is fixed
        assert self.test_config.MAX_RESULTS == 5
        assert self.rag_system.vector_store.max_results == 5
        
        print("✓ MAX_RESULTS config is fixed to 5")
    
    def test_vector_store_search_with_fixed_config(self):
        """Test vector store search works with the fixed config."""
        # Create test course content
        course_content = """Course Title: Test Programming Course
Course Link: https://example.com/test-course
Course Instructor: Dr. Test

Lesson 1: Introduction to Programming
Programming is the process of creating computer software.
It involves writing code in various programming languages.
Common programming languages include Python, Java, and JavaScript.

Lesson 2: Variables and Data Types
Variables are used to store data in programming.
Different data types include integers, floats, strings, and booleans.
Understanding data types is fundamental to programming.
"""
        
        # Create test file and add to system
        test_file = self.create_test_course_file("test_course.txt", course_content)
        course, chunks = self.rag_system.add_course_document(test_file)
        
        # Verify course was added
        assert course is not None
        assert course.title == "Test Programming Course"
        assert chunks > 0
        
        # Test vector store search - this should work now
        results = self.rag_system.vector_store.search(
            query="What is programming?",
            course_name=None,
            lesson_number=None
        )
        
        # Verify search results work
        assert results.error is None
        assert not results.is_empty()
        assert len(results.documents) > 0
        assert len(results.metadata) > 0
        
        print("✓ Vector store search works with fixed MAX_RESULTS")
    
    def test_course_search_tool_with_fixed_config(self):
        """Test CourseSearchTool works with the fixed config."""
        # Create test course content
        course_content = """Course Title: Machine Learning Fundamentals
Course Link: https://example.com/ml-fundamentals
Course Instructor: Dr. ML

Lesson 1: What is Machine Learning?
Machine learning is a subset of artificial intelligence.
It enables systems to learn and improve from experience.
ML algorithms build mathematical models based on sample data.

Lesson 2: Types of Machine Learning
There are three main types of machine learning:
1. Supervised learning
2. Unsupervised learning  
3. Reinforcement learning
Each type has different applications and use cases.
"""
        
        # Create test file and add to system
        test_file = self.create_test_course_file("ml_course.txt", course_content)
        course, chunks = self.rag_system.add_course_document(test_file)
        
        # Test CourseSearchTool execute - this should work now
        result = self.rag_system.search_tool.execute(
            query="What are the types of machine learning?",
            course_name="Machine Learning Fundamentals",
            lesson_number=2
        )
        
        # Verify search tool result
        assert result is not None
        assert "machine learning" in result.lower()
        assert "Machine Learning Fundamentals" in result
        assert "Lesson 2" in result
        
        # Verify sources are tracked
        assert len(self.rag_system.search_tool.last_sources) > 0
        
        print("✓ CourseSearchTool works with fixed MAX_RESULTS")
    
    def test_rag_system_end_to_end_with_fixed_config(self):
        """Test the complete RAG system end-to-end with fixed config."""
        # Create test course content
        course_content = """Course Title: Web Development Basics
Course Link: https://example.com/web-dev
Course Instructor: Dr. Web

Lesson 1: HTML Fundamentals
HTML stands for HyperText Markup Language.
It is the standard markup language for creating web pages.
HTML elements are represented by tags like <h1>, <p>, <div>, etc.

Lesson 2: CSS Basics
CSS stands for Cascading Style Sheets.
It is used to style and layout web pages.
CSS controls the colors, fonts, spacing, and positioning of HTML elements.
"""
        
        # Create test file and add to system
        test_file = self.create_test_course_file("web_dev_course.txt", course_content)
        course, chunks = self.rag_system.add_course_document(test_file)
        
        # Mock the AI generator to return a successful response
        self.mock_ai_generator.generate_response.return_value = "HTML is the standard markup language for creating web pages. It uses tags to structure content."
        
        # Execute a complete RAG query
        result, sources = self.rag_system.query(
            "What is HTML and how does it work?",
            session_id="test_session"
        )
        
        # Verify the complete flow works
        assert result is not None
        assert "HTML" in result
        assert sources == []  # No sources since we mocked the AI generator
        
        # Verify AI generator was called with tools
        self.mock_ai_generator.generate_response.assert_called_once()
        call_args = self.mock_ai_generator.generate_response.call_args
        assert "tools" in call_args.kwargs
        assert "tool_manager" in call_args.kwargs
        
        print("✓ Complete RAG system works end-to-end with fixed MAX_RESULTS")
    
    def test_vector_store_error_handling_improvement(self):
        """Test the improved error handling in vector store."""
        # Test with zero limit to ensure it's handled gracefully
        results = self.rag_system.vector_store.search(
            query="test query",
            limit=0  # This should be handled gracefully now
        )
        
        # The search should work with the fallback value
        # It might return empty results but shouldn't crash
        assert results is not None
        # The error should be None or a valid error message, not a crash
        assert results.error is None or "Search error:" in results.error
        
        print("✓ Vector store handles zero limit gracefully")
    
    def teardown_method(self):
        """Clean up after each test method."""
        # Clean up temporary files
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)