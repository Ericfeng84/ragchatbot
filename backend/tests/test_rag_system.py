"""
Tests for RAG system to evaluate how it handles content-query related questions.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from typing import List, Tuple, Optional, Dict

# Import the classes we're testing
from rag_system import RAGSystem
from config import Config


class TestRAGSystem:
    """Test cases for RAG system content-query handling"""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create a mock config
        self.mock_config = Mock(spec=Config)
        self.mock_config.CHUNK_SIZE = 800
        self.mock_config.CHUNK_OVERLAP = 100
        self.mock_config.CHROMA_PATH = "./test_chroma_db"
        self.mock_config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
        self.mock_config.MAX_RESULTS = 5
        self.mock_config.MAX_HISTORY = 2
        self.mock_config.ANTHROPIC_API_KEY = "test_api_key"
        self.mock_config.ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
        self.mock_config.ANTHROPIC_BASE_URL = "https://api.anthropic.com"
        
        # Create RAG system with mocked dependencies
        with patch('rag_system.DocumentProcessor'), \
             patch('rag_system.VectorStore'), \
             patch('rag_system.AIGenerator'), \
             patch('rag_system.SessionManager'), \
             patch('rag_system.ToolManager'), \
             patch('rag_system.CourseSearchTool'):
            
            self.rag_system = RAGSystem(self.mock_config)
            
            # Mock the components
            self.rag_system.document_processor = Mock()
            self.rag_system.vector_store = Mock()
            self.rag_system.ai_generator = Mock()
            self.rag_system.session_manager = Mock()
            self.rag_system.tool_manager = Mock()
            self.rag_system.search_tool = Mock()
    
    def test_query_with_course_specific_question(self):
        """Test RAG system handles course-specific questions correctly."""
        # Setup mocks
        self.rag_system.session_manager.get_conversation_history.return_value = None
        self.rag_system.ai_generator.generate_response.return_value = "Course content response"
        self.rag_system.tool_manager.get_last_sources.return_value = ["Course 1 - Lesson 1"]
        self.rag_system.tool_manager.get_tool_definitions.return_value = [
            {"name": "search_course_content", "description": "Search tool"}
        ]
        
        # Execute query
        result, sources = self.rag_system.query(
            "What is machine learning in the AI Course?",
            session_id="test_session"
        )
        
        # Verify AI generator was called with tools
        self.rag_system.ai_generator.generate_response.assert_called_once()
        call_args = self.rag_system.ai_generator.generate_response.call_args
        
        # Verify tools were provided
        assert "tools" in call_args.kwargs
        assert "tool_manager" in call_args.kwargs
        assert call_args.kwargs["tool_manager"] == self.rag_system.tool_manager
        
        # Verify query was included
        assert "Answer this question about course materials: What is machine learning in the AI Course?" in call_args.kwargs["query"]
        
        # Verify session history was requested
        self.rag_system.session_manager.get_conversation_history.assert_called_once_with("test_session")
        
        # Verify sources were retrieved
        self.rag_system.tool_manager.get_last_sources.assert_called_once()
        
        # Verify sources were reset
        self.rag_system.tool_manager.reset_sources.assert_called_once()
        
        # Verify conversation was updated
        self.rag_system.session_manager.add_exchange.assert_called_once_with(
            "test_session",
            "What is machine learning in the AI Course?",
            "Course content response"
        )
        
        # Verify results
        assert result == "Course content response"
        assert sources == ["Course 1 - Lesson 1"]
    
    def test_query_with_general_knowledge_question(self):
        """Test RAG system handles general knowledge questions correctly."""
        # Setup mocks
        self.rag_system.session_manager.get_conversation_history.return_value = None
        self.rag_system.ai_generator.generate_response.return_value = "General knowledge response"
        self.rag_system.tool_manager.get_last_sources.return_value = []
        self.rag_system.tool_manager.get_tool_definitions.return_value = [
            {"name": "search_course_content", "description": "Search tool"}
        ]
        
        # Execute query
        result, sources = self.rag_system.query(
            "What is the capital of France?",
            session_id="test_session"
        )
        
        # Verify AI generator was called with tools (AI decides whether to use them)
        self.rag_system.ai_generator.generate_response.assert_called_once()
        
        # Verify results
        assert result == "General knowledge response"
        assert sources == []
    
    def test_query_without_session_id(self):
        """Test RAG system handles queries without session ID."""
        # Setup mocks
        self.rag_system.session_manager.get_conversation_history.return_value = None
        self.rag_system.ai_generator.generate_response.return_value = "Response without session"
        self.rag_system.tool_manager.get_last_sources.return_value = []
        self.rag_system.tool_manager.get_tool_definitions.return_value = [
            {"name": "search_course_content", "description": "Search tool"}
        ]
        
        # Execute query without session
        result, sources = self.rag_system.query("Test query")
        
        # Verify session history was not requested
        self.rag_system.session_manager.get_conversation_history.assert_not_called()
        
        # Verify conversation was not updated
        self.rag_system.session_manager.add_exchange.assert_not_called()
        
        # Verify results
        assert result == "Response without session"
        assert sources == []
    
    def test_query_with_conversation_history(self):
        """Test RAG system includes conversation history in queries."""
        # Setup mocks
        mock_history = "User: Previous question\nAssistant: Previous answer"
        self.rag_system.session_manager.get_conversation_history.return_value = mock_history
        self.rag_system.ai_generator.generate_response.return_value = "Response with history"
        self.rag_system.tool_manager.get_last_sources.return_value = []
        self.rag_system.tool_manager.get_tool_definitions.return_value = [
            {"name": "search_course_content", "description": "Search tool"}
        ]
        
        # Execute query
        result, sources = self.rag_system.query(
            "Follow-up question",
            session_id="test_session"
        )
        
        # Verify AI generator was called with history
        call_args = self.rag_system.ai_generator.generate_response.call_args
        assert call_args.kwargs["conversation_history"] == mock_history
        
        # Verify results
        assert result == "Response with history"
        assert sources == []
    
    def test_query_with_search_error(self):
        """Test RAG system handles search errors gracefully."""
        # Setup mocks - simulate search error
        self.rag_system.session_manager.get_conversation_history.return_value = None
        self.rag_system.ai_generator.generate_response.return_value = "Search failed, please try again"
        self.rag_system.tool_manager.get_last_sources.return_value = []
        self.rag_system.tool_manager.get_tool_definitions.return_value = [
            {"name": "search_course_content", "description": "Search tool"}
        ]
        
        # Execute query
        result, sources = self.rag_system.query(
            "Query that causes search error",
            session_id="test_session"
        )
        
        # Verify AI generator was still called
        self.rag_system.ai_generator.generate_response.assert_called_once()
        
        # Verify error handling
        assert result == "Search failed, please try again"
        assert sources == []
    
    def test_query_with_empty_search_results(self):
        """Test RAG system handles empty search results."""
        # Setup mocks - simulate empty search results
        self.rag_system.session_manager.get_conversation_history.return_value = None
        self.rag_system.ai_generator.generate_response.return_value = "No relevant content found"
        self.rag_system.tool_manager.get_last_sources.return_value = []
        self.rag_system.tool_manager.get_tool_definitions.return_value = [
            {"name": "search_course_content", "description": "Search tool"}
        ]
        
        # Execute query
        result, sources = self.rag_system.query(
            "Query with no results",
            session_id="test_session"
        )
        
        # Verify AI generator was called
        self.rag_system.ai_generator.generate_response.assert_called_once()
        
        # Verify empty results handling
        assert result == "No relevant content found"
        assert sources == []
    
    def test_get_course_analytics(self):
        """Test RAG system provides course analytics."""
        # Setup mocks
        self.rag_system.vector_store.get_course_count.return_value = 5
        self.rag_system.vector_store.get_existing_course_titles.return_value = [
            "Course 1", "Course 2", "Course 3", "Course 4", "Course 5"
        ]
        
        # Get analytics
        analytics = self.rag_system.get_course_analytics()
        
        # Verify vector store was queried
        self.rag_system.vector_store.get_course_count.assert_called_once()
        self.rag_system.vector_store.get_existing_course_titles.assert_called_once()
        
        # Verify analytics format
        assert analytics["total_courses"] == 5
        assert analytics["course_titles"] == [
            "Course 1", "Course 2", "Course 3", "Course 4", "Course 5"
        ]
    
    def test_add_course_document_success(self):
        """Test adding a course document successfully."""
        # Setup mocks
        mock_course = Mock()
        mock_course.title = "Test Course"
        mock_chunks = [Mock(), Mock(), Mock()]
        
        self.rag_system.document_processor.process_course_document.return_value = (mock_course, mock_chunks)
        
        # Add document
        result_course, result_count = self.rag_system.add_course_document("test_file.txt")
        
        # Verify document processing
        self.rag_system.document_processor.process_course_document.assert_called_once_with("test_file.txt")
        
        # Verify vector store operations
        self.rag_system.vector_store.add_course_metadata.assert_called_once_with(mock_course)
        self.rag_system.vector_store.add_course_content.assert_called_once_with(mock_chunks)
        
        # Verify results
        assert result_course == mock_course
        assert result_count == 3
    
    def test_add_course_document_error(self):
        """Test handling errors when adding course documents."""
        # Setup mocks - simulate processing error
        self.rag_system.document_processor.process_course_document.side_effect = Exception("Processing failed")
        
        # Add document
        result_course, result_count = self.rag_system.add_course_document("invalid_file.txt")
        
        # Verify error handling
        assert result_course is None
        assert result_count == 0
    
    def test_add_course_folder(self):
        """Test adding multiple course documents from a folder."""
        # Setup mocks
        mock_course1 = Mock()
        mock_course1.title = "Course 1"
        mock_chunks1 = [Mock(), Mock()]
        
        mock_course2 = Mock()
        mock_course2.title = "Course 2"
        mock_chunks2 = [Mock(), Mock(), Mock()]
        
        self.rag_system.document_processor.process_course_document.side_effect = [
            (mock_course1, mock_chunks1),
            (mock_course2, mock_chunks2)
        ]
        self.rag_system.vector_store.get_existing_course_titles.return_value = []
        
        with patch('os.path.exists', return_value=True), \
             patch('os.listdir', return_value=['file1.txt', 'file2.txt']), \
             patch('os.path.isfile', return_value=True):
            
            # Add folder
            result_courses, result_chunks = self.rag_system.add_course_folder("test_folder")
            
            # Verify results
            assert result_courses == 2
            assert result_chunks == 5
            
            # Verify vector store operations
            assert self.rag_system.vector_store.add_course_metadata.call_count == 2
            assert self.rag_system.vector_store.add_course_content.call_count == 2
    
    def test_query_failed_scenario(self):
        """Test the specific scenario where query fails with 'query failed' message."""
        # Setup mocks - simulate the failure scenario
        self.rag_system.session_manager.get_conversation_history.return_value = None
        self.rag_system.ai_generator.generate_response.return_value = "query failed"
        self.rag_system.tool_manager.get_last_sources.return_value = []
        self.rag_system.tool_manager.get_tool_definitions.return_value = [
            {"name": "search_course_content", "description": "Search tool"}
        ]
        
        # Execute query that should fail
        result, sources = self.rag_system.query(
            "Content-related question that fails",
            session_id="test_session"
        )
        
        # Verify the failure scenario
        assert result == "query failed"
        assert sources == []
        
        # Verify AI generator was still called (failure happens in AI response)
        self.rag_system.ai_generator.generate_response.assert_called_once()
        
        # Verify tool manager operations were still attempted
        self.rag_system.tool_manager.get_last_sources.assert_called_once()
        self.rag_system.tool_manager.reset_sources.assert_called_once()