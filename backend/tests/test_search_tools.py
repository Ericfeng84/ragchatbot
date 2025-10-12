"""
Tests for CourseSearchTool and ToolManager classes.
"""

import pytest
from unittest.mock import Mock, patch
from typing import Optional

# Import the classes we're testing
from search_tools import CourseSearchTool, ToolManager
from vector_store import VectorStore, SearchResults


class TestCourseSearchTool:
    """Test cases for CourseSearchTool.execute() method"""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create a mock vector store
        self.mock_vector_store = Mock(spec=VectorStore)
        self.search_tool = CourseSearchTool(self.mock_vector_store)
    
    def test_execute_with_successful_search(self):
        """Test execute method returns formatted results when search succeeds."""
        # Mock successful search results
        mock_results = Mock(spec=SearchResults)
        mock_results.error = None
        mock_results.is_empty.return_value = False
        mock_results.documents = ["Document 1 content", "Document 2 content"]
        mock_results.metadata = [
            {"course_title": "Test Course", "lesson_number": 1},
            {"course_title": "Test Course", "lesson_number": 2}
        ]
        
        self.mock_vector_store.search.return_value = mock_results
        
        # Execute the search
        result = self.search_tool.execute(
            query="test query",
            course_name="Test Course",
            lesson_number=1
        )
        
        # Verify the search was called with correct parameters
        self.mock_vector_store.search.assert_called_once_with(
            query="test query",
            course_name="Test Course",
            lesson_number=1
        )
        
        # Verify the result format
        expected = "[Test Course - Lesson 1]\nDocument 1 content\n\n[Test Course - Lesson 2]\nDocument 2 content"
        assert result == expected
        
        # Verify sources are tracked
        assert self.search_tool.last_sources == ["Test Course - Lesson 1", "Test Course - Lesson 2"]
    
    def test_execute_with_search_error(self):
        """Test execute method returns error message when search fails."""
        # Mock search error
        mock_results = Mock(spec=SearchResults)
        mock_results.error = "Search error: Connection failed"
        
        self.mock_vector_store.search.return_value = mock_results
        
        # Execute the search
        result = self.search_tool.execute(query="test query")
        
        # Verify the error is returned
        assert result == "Search error: Connection failed"
        
        # Verify no sources are tracked
        assert self.search_tool.last_sources == []
    
    def test_execute_with_empty_results(self):
        """Test execute method returns appropriate message for empty results."""
        # Mock empty search results
        mock_results = Mock(spec=SearchResults)
        mock_results.error = None
        mock_results.is_empty.return_value = True
        
        self.mock_vector_store.search.return_value = mock_results
        
        # Execute the search without filters
        result = self.search_tool.execute(query="test query")
        assert result == "No relevant content found."
        
        # Execute the search with course filter
        result = self.search_tool.execute(query="test query", course_name="Test Course")
        assert result == "No relevant content found in course 'Test Course'."
        
        # Execute the search with lesson filter
        result = self.search_tool.execute(query="test query", lesson_number=1)
        assert result == "No relevant content found in lesson 1."
        
        # Execute the search with both filters
        result = self.search_tool.execute(
            query="test query", 
            course_name="Test Course", 
            lesson_number=1
        )
        assert result == "No relevant content found in course 'Test Course' in lesson 1."
    
    def test_execute_with_minimal_parameters(self):
        """Test execute method works with only required query parameter."""
        # Mock successful search results
        mock_results = Mock(spec=SearchResults)
        mock_results.error = None
        mock_results.is_empty.return_value = False
        mock_results.documents = ["Document content"]
        mock_results.metadata = [{"course_title": "Test Course"}]
        
        self.mock_vector_store.search.return_value = mock_results
        
        # Execute with only query
        result = self.search_tool.execute(query="test query")
        
        # Verify search was called correctly
        self.mock_vector_store.search.assert_called_once_with(
            query="test query",
            course_name=None,
            lesson_number=None
        )
        
        # Verify result format
        assert result == "[Test Course]\nDocument content"
    
    def test_format_results_with_missing_metadata(self):
        """Test _format_results handles missing metadata gracefully."""
        # Mock results with missing metadata
        mock_results = Mock(spec=SearchResults)
        mock_results.error = None
        mock_results.is_empty.return_value = False
        mock_results.documents = ["Document content"]
        mock_results.metadata = [{}]  # Empty metadata
        
        self.mock_vector_store.search.return_value = mock_results
        
        # Execute the search
        result = self.search_tool.execute(query="test query")
        
        # Verify result handles missing metadata
        assert result == "[unknown]\nDocument content"
        assert self.search_tool.last_sources == ["unknown"]


class TestToolManager:
    """Test cases for ToolManager class"""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.tool_manager = ToolManager()
        self.mock_tool = Mock()
        self.mock_tool.get_tool_definition.return_value = {
            "name": "test_tool",
            "description": "A test tool"
        }
        self.mock_tool.execute.return_value = "Tool executed successfully"
    
    def test_register_tool(self):
        """Test tool registration works correctly."""
        # Register the mock tool
        self.tool_manager.register_tool(self.mock_tool)
        
        # Verify tool is registered
        assert "test_tool" in self.tool_manager.tools
        assert self.tool_manager.tools["test_tool"] == self.mock_tool
    
    def test_register_tool_without_name(self):
        """Test registration fails for tool without name."""
        # Mock tool without name
        self.mock_tool.get_tool_definition.return_value = {"description": "No name"}
        
        # Verify registration raises error
        with pytest.raises(ValueError, match="Tool must have a 'name' in its definition"):
            self.tool_manager.register_tool(self.mock_tool)
    
    def test_get_tool_definitions(self):
        """Test getting all tool definitions."""
        # Register the mock tool
        self.tool_manager.register_tool(self.mock_tool)
        
        # Get tool definitions
        definitions = self.tool_manager.get_tool_definitions()
        
        # Verify definitions
        assert len(definitions) == 1
        assert definitions[0]["name"] == "test_tool"
    
    def test_execute_tool(self):
        """Test executing a tool by name."""
        # Register the mock tool
        self.tool_manager.register_tool(self.mock_tool)
        
        # Execute the tool
        result = self.tool_manager.execute_tool("test_tool", param1="value1")
        
        # Verify execution
        assert result == "Tool executed successfully"
        self.mock_tool.execute.assert_called_once_with(param1="value1")
    
    def test_execute_nonexistent_tool(self):
        """Test executing a tool that doesn't exist."""
        # Execute nonexistent tool
        result = self.tool_manager.execute_tool("nonexistent_tool")
        
        # Verify error message
        assert result == "Tool 'nonexistent_tool' not found"
    
    def test_get_last_sources(self):
        """Test getting sources from search tools."""
        # Create a mock search tool with sources
        mock_search_tool = Mock()
        mock_search_tool.last_sources = ["Source 1", "Source 2"]
        mock_search_tool.get_tool_definition.return_value = {
            "name": "search_tool",
            "description": "A search tool"
        }
        
        # Register the tool
        self.tool_manager.register_tool(mock_search_tool)
        
        # Get sources
        sources = self.tool_manager.get_last_sources()
        
        # Verify sources
        assert sources == ["Source 1", "Source 2"]
    
    def test_reset_sources(self):
        """Test resetting sources from all tools."""
        # Create mock tools with sources
        mock_search_tool = Mock()
        mock_search_tool.last_sources = ["Source 1", "Source 2"]
        mock_search_tool.get_tool_definition.return_value = {
            "name": "search_tool",
            "description": "A search tool"
        }
        
        # Register the tool
        self.tool_manager.register_tool(mock_search_tool)
        
        # Reset sources
        self.tool_manager.reset_sources()
        
        # Verify sources are reset
        assert mock_search_tool.last_sources == []