"""
Integration tests to test the actual RAG system behavior and identify issues.
"""

import pytest
import os
import tempfile
from unittest.mock import patch, Mock

# Import the classes we're testing
from rag_system import RAGSystem
from config import config


class TestIntegration:
    """Integration tests for the RAG system"""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create a temporary directory for test data
        self.temp_dir = tempfile.mkdtemp()
        self.test_chroma_path = os.path.join(self.temp_dir, "test_chroma_db")
        
        # Create a test config
        self.test_config = config
        self.test_config.CHROMA_PATH = self.test_chroma_path
        self.test_config.MAX_RESULTS = 3
        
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
    
    def test_vector_store_search_functionality(self):
        """Test the vector store search functionality directly."""
        # Create test course content
        course_content = """Course Title: Introduction to Python Programming
Course Link: https://example.com/python-course
Course Instructor: Dr. Smith

Lesson 1: Getting Started with Python
Lesson Link: https://example.com/lesson1
Python is a high-level programming language that is easy to learn.
It has a simple syntax that makes it perfect for beginners.
You can use Python for web development, data analysis, and automation.

Lesson 2: Variables and Data Types
Lesson Link: https://example.com/lesson2
Variables in Python are used to store data values.
Python supports various data types including integers, floats, strings, and booleans.
You can create a variable by simply assigning a value to it.
"""
        
        # Create test file and add to system
        test_file = self.create_test_course_file("test_course.txt", course_content)
        course, chunks = self.rag_system.add_course_document(test_file)
        
        # Verify course was added
        assert course is not None
        assert course.title == "Introduction to Python Programming"
        assert chunks > 0
        
        # Test vector store search
        results = self.rag_system.vector_store.search(
            query="What is Python?",
            course_name=None,
            lesson_number=None
        )
        
        # Verify search results
        assert results.error is None
        assert not results.is_empty()
        assert len(results.documents) > 0
        assert len(results.metadata) > 0
        
        # Test search with course filter
        results = self.rag_system.vector_store.search(
            query="Python programming",
            course_name="Introduction to Python Programming"
        )
        
        # Verify filtered search results
        assert results.error is None
        assert not results.is_empty()
        
        # Test search with lesson filter
        results = self.rag_system.vector_store.search(
            query="variables",
            lesson_number=2
        )
        
        # Verify lesson-filtered search results
        assert results.error is None
        assert not results.is_empty()
    
    def test_course_search_tool_execute(self):
        """Test CourseSearchTool execute method with real vector store."""
        # Create test course content
        course_content = """Course Title: Machine Learning Basics
Course Link: https://example.com/ml-course
Course Instructor: Dr. Johnson

Lesson 1: Introduction to Machine Learning
Machine learning is a subset of artificial intelligence.
It enables computers to learn from data without being explicitly programmed.
Common types include supervised, unsupervised, and reinforcement learning.

Lesson 2: Supervised Learning
Supervised learning uses labeled data to train models.
Examples include classification and regression problems.
The model learns patterns from input-output pairs.
"""
        
        # Create test file and add to system
        test_file = self.create_test_course_file("ml_course.txt", course_content)
        course, chunks = self.rag_system.add_course_document(test_file)
        
        # Test CourseSearchTool execute
        result = self.rag_system.search_tool.execute(
            query="What is supervised learning?",
            course_name="Machine Learning Basics",
            lesson_number=2
        )
        
        # Verify search tool result
        assert result is not None
        assert "supervised learning" in result.lower()
        assert "Machine Learning Basics" in result
        assert "Lesson 2" in result
        
        # Verify sources are tracked
        assert len(self.rag_system.search_tool.last_sources) > 0
        assert "Machine Learning Basics - Lesson 2" in self.rag_system.search_tool.last_sources
        
        # Test search without filters
        result = self.rag_system.search_tool.execute(query="machine learning")
        
        # Verify unfiltered search
        assert result is not None
        assert "Machine Learning Basics" in result
    
    def test_query_failed_scenario_simulation(self):
        """Test the scenario that leads to 'query failed' response."""
        # Create test course content
        course_content = """Course Title: Data Science Course
Course Link: https://example.com/ds-course
Course Instructor: Dr. Brown

Lesson 1: Data Science Introduction
Data science is an interdisciplinary field.
It combines statistics, mathematics, and computer science.
Data scientists analyze complex data to gain insights.
"""
        
        # Create test file and add to system
        test_file = self.create_test_course_file("ds_course.txt", course_content)
        course, chunks = self.rag_system.add_course_document(test_file)
        
        # Mock the AI generator to return "query failed" to simulate the issue
        self.mock_ai_generator.generate_response.return_value = "query failed"
        self.rag_system.ai_generator = self.mock_ai_generator
        
        # Execute a query that should trigger the issue
        result, sources = self.rag_system.query(
            "What is data science?",
            session_id="test_session"
        )
        
        # Verify the "query failed" response
        assert result == "query failed"
        assert sources == []
        
        # Verify that the system components were called correctly
        self.mock_ai_generator.generate_response.assert_called_once()
        
        # Check what parameters were passed to the AI generator
        call_args = self.mock_ai_generator.generate_response.call_args
        assert "tools" in call_args.kwargs
        assert "tool_manager" in call_args.kwargs
        assert call_args.kwargs["tool_manager"] == self.rag_system.tool_manager
    
    def test_ai_generator_error_simulation(self):
        """Test AI generator error handling."""
        # Create test course content
        course_content = """Course Title: Web Development Course
Course Link: https://example.com/web-course
Course Instructor: Dr. Davis

Lesson 1: HTML Basics
HTML is the standard markup language for creating web pages.
It describes the structure and content of a webpage.
HTML elements are represented by tags.
"""
        
        # Create test file and add to system
        test_file = self.create_test_course_file("web_course.txt", course_content)
        course, chunks = self.rag_system.add_course_document(test_file)
        
        # Mock the AI generator to raise an exception
        self.mock_ai_generator.generate_response.side_effect = Exception("API call failed")
        self.rag_system.ai_generator = self.mock_ai_generator
        
        # Execute a query and handle the exception
        try:
            result, sources = self.rag_system.query(
                "What is HTML?",
                session_id="test_session"
            )
            # If no exception is raised, this might be where "query failed" comes from
            assert False, "Expected an exception but none was raised"
        except Exception as e:
            # Verify the exception was propagated
            assert str(e) == "API call failed"
    
    def test_search_tool_error_simulation(self):
        """Test search tool error handling."""
        # Mock the search tool to return an error
        with patch.object(self.rag_system.search_tool, 'execute', return_value="Search error: Vector store unavailable"):
            # Mock the AI generator to use the search tool and get the error
            def mock_generate_response(query, conversation_history=None, tools=None, tool_manager=None):
                if tools and tool_manager:
                    # Simulate tool use
                    tool_result = tool_manager.execute_tool("search_course_content", query="test")
                    return f"Search failed: {tool_result}"
                return "No tools available"
            
            self.mock_ai_generator.generate_response.side_effect = mock_generate_response
            self.rag_system.ai_generator = self.mock_ai_generator
            
            # Execute a query
            result, sources = self.rag_system.query(
                "Test query",
                session_id="test_session"
            )
            
            # Verify the error was propagated
            assert "Search failed" in result
            assert "Vector store unavailable" in result
    
    def test_empty_vector_store_scenario(self):
        """Test behavior with empty vector store."""
        # Don't add any course content
        
        # Mock the AI generator to handle empty results
        def mock_generate_response(query, conversation_history=None, tools=None, tool_manager=None):
            if tools and tool_manager:
                # Simulate tool use
                tool_result = tool_manager.execute_tool("search_course_content", query="test")
                if "No relevant content found" in tool_result:
                    return "I don't have information about that topic in my course materials."
                return f"Found: {tool_result}"
            return "No tools available"
        
        self.mock_ai_generator.generate_response.side_effect = mock_generate_response
        self.rag_system.ai_generator = self.mock_ai_generator
        
        # Execute a query on empty vector store
        result, sources = self.rag_system.query(
            "What is quantum physics?",
            session_id="test_session"
        )
        
        # Verify empty results handling
        assert "I don't have information" in result
        assert sources == []
    
    def teardown_method(self):
        """Clean up after each test method."""
        # Clean up temporary files
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)