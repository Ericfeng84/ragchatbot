"""
Debug test to identify the source of 'query failed' issue.
"""

import pytest
import os
from unittest.mock import patch, Mock

# Import the classes we're testing
from rag_system import RAGSystem
from config import config


class TestDebugQueryFailed:
    """Debug tests to identify the source of 'query failed' issue"""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create a test config
        self.test_config = config
        
        # Create RAG system with real components
        with patch('rag_system.AIGenerator') as mock_ai_gen:
            # Mock the AI generator to avoid real API calls but keep real behavior
            self.mock_ai_generator = Mock()
            mock_ai_gen.return_value = self.mock_ai_generator
            self.rag_system = RAGSystem(self.test_config)
    
    def test_real_vector_store_behavior(self):
        """Test the real vector store behavior with actual data."""
        # Check if there are existing courses in the vector store
        course_count = self.rag_system.vector_store.get_course_count()
        course_titles = self.rag_system.vector_store.get_existing_course_titles()
        
        print(f"Found {course_count} courses: {course_titles}")
        
        if course_count > 0:
            # Test search with existing data
            results = self.rag_system.vector_store.search(
                query="Python programming",
                course_name=None,
                lesson_number=None
            )
            
            print(f"Search results error: {results.error}")
            print(f"Search results empty: {results.is_empty()}")
            print(f"Search results documents: {len(results.documents)}")
            
            # Test CourseSearchTool with real data
            tool_result = self.rag_system.search_tool.execute(
                query="Python programming"
            )
            print(f"CourseSearchTool result: {tool_result}")
            
            # Test what happens when AI generator is called with real tools
            self.mock_ai_generator.generate_response.return_value = "query failed"
            
            result, sources = self.rag_system.query(
                "What is Python programming?",
                session_id="test_session"
            )
            
            print(f"RAG system result: {result}")
            print(f"RAG system sources: {sources}")
            
            # Check what was passed to the AI generator
            call_args = self.mock_ai_generator.generate_response.call_args
            print(f"AI generator called with: {call_args}")
            
            # Verify the "query failed" scenario
            assert result == "query failed"
    
    def test_ai_generator_response_patterns(self):
        """Test different AI generator response patterns."""
        # Test 1: AI generator returns "query failed"
        self.mock_ai_generator.generate_response.return_value = "query failed"
        
        result, sources = self.rag_system.query(
            "Test question",
            session_id="test_session"
        )
        
        assert result == "query failed"
        print("✓ Confirmed: AI generator returning 'query failed' causes the issue")
        
        # Test 2: AI generator returns normal response
        self.mock_ai_generator.generate_response.return_value = "Normal response about course content"
        
        result, sources = self.rag_system.query(
            "Test question",
            session_id="test_session"
        )
        
        assert result == "Normal response about course content"
        print("✓ Confirmed: Normal AI generator responses work correctly")
        
        # Test 3: AI generator raises exception
        self.mock_ai_generator.generate_response.side_effect = Exception("API error")
        
        try:
            result, sources = self.rag_system.query(
                "Test question",
                session_id="test_session"
            )
            print("✗ Unexpected: Exception was not propagated")
        except Exception as e:
            assert str(e) == "API error"
            print("✓ Confirmed: AI generator exceptions are propagated")
    
    def test_search_tool_error_scenarios(self):
        """Test various search tool error scenarios."""
        # Test 1: Search tool returns error
        with patch.object(self.rag_system.search_tool, 'execute', return_value="Search error: Connection failed"):
            # Mock AI generator to use the search tool
            def mock_generate_response(query, conversation_history=None, tools=None, tool_manager=None):
                if tools and tool_manager:
                    tool_result = tool_manager.execute_tool("search_course_content", query="test")
                    return f"Search failed: {tool_result}"
                return "No tools available"
            
            self.mock_ai_generator.generate_response.side_effect = mock_generate_response
            
            result, sources = self.rag_system.query(
                "Test question",
                session_id="test_session"
            )
            
            assert "Search failed" in result
            assert "Connection failed" in result
            print("✓ Confirmed: Search tool errors are properly propagated")
        
        # Test 2: Search tool returns empty results
        with patch.object(self.rag_system.search_tool, 'execute', return_value="No relevant content found."):
            # Mock AI generator to handle empty results
            def mock_generate_response(query, conversation_history=None, tools=None, tool_manager=None):
                if tools and tool_manager:
                    tool_result = tool_manager.execute_tool("search_course_content", query="test")
                    if "No relevant content found" in tool_result:
                        return "I don't have information about that topic."
                    return f"Found: {tool_result}"
                return "No tools available"
            
            self.mock_ai_generator.generate_response.side_effect = mock_generate_response
            
            result, sources = self.rag_system.query(
                "Test question",
                session_id="test_session"
            )
            
            assert "I don't have information" in result
            print("✓ Confirmed: Empty search results are handled gracefully")
    
    def test_system_prompt_analysis(self):
        """Analyze the system prompt to understand potential issues."""
        system_prompt = self.rag_system.ai_generator.SYSTEM_PROMPT
        
        print("System Prompt Analysis:")
        print("=" * 50)
        print(system_prompt)
        print("=" * 50)
        
        # Check for any instructions that might cause "query failed"
        assert "query failed" not in system_prompt.lower()
        print("✓ System prompt does not contain 'query failed'")
        
        # Check for error handling instructions
        assert "if search yields no results" in system_prompt.lower()
        print("✓ System prompt contains instructions for handling no results")
    
    def test_tool_integration_flow(self):
        """Test the complete tool integration flow."""
        # Mock the AI generator to simulate the actual tool calling flow
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "search_course_content"
        mock_tool_use.id = "tool_123"
        mock_tool_use.input = {"query": "test query"}
        
        mock_initial_response = Mock()
        mock_initial_response.stop_reason = "tool_use"
        mock_initial_response.content = [mock_tool_use]
        
        mock_final_response = Mock()
        mock_final_response.content = [Mock(text="query failed")]
        
        # Set up the mock client to simulate the actual flow
        self.mock_ai_generator.client = Mock()
        self.mock_ai_generator.client.messages.create.side_effect = [
            mock_initial_response,
            mock_final_response
        ]
        
        # Mock the _handle_tool_execution method to return the failed response
        self.mock_ai_generator._handle_tool_execution.return_value = "query failed"
        
        # Execute query
        result, sources = self.rag_system.query(
            "Test question",
            session_id="test_session"
        )
        
        # Verify the flow
        assert result == "query failed"
        print("✓ Confirmed: Tool execution flow can result in 'query failed'")
        
        # Check what the search tool returned
        call_args = self.mock_ai_generator._handle_tool_execution.call_args
        print(f"Tool execution called with: {call_args}")