"""
Tests for AIGenerator class to verify it correctly calls CourseSearchTool.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from typing import List, Optional

# Import the classes we're testing
from ai_generator import AIGenerator


class TestAIGenerator:
    """Test cases for AIGenerator class"""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.api_key = "test_api_key"
        self.model = "claude-sonnet-4-20250514"
        self.base_url = "https://api.anthropic.com"
        
        # Create AIGenerator instance
        with patch('ai_generator.anthropic.Anthropic'):
            self.ai_generator = AIGenerator(
                api_key=self.api_key,
                model=self.model,
                base_url=self.base_url
            )
    
    @patch('ai_generator.anthropic.Anthropic')
    def test_initialization(self, mock_anthropic):
        """Test AIGenerator initialization with correct parameters."""
        # Create instance
        ai_gen = AIGenerator(
            api_key=self.api_key,
            model=self.model,
            base_url=self.base_url
        )
        
        # Verify Anthropic client was created with correct parameters
        mock_anthropic.assert_called_once_with(
            api_key=self.api_key,
            base_url=self.base_url
        )
        
        # Verify base parameters are set correctly
        assert ai_gen.model == self.model
        assert ai_gen.base_params["model"] == self.model
        assert ai_gen.base_params["temperature"] == 0
        assert ai_gen.base_params["max_tokens"] == 800
    
    @patch('ai_generator.anthropic.Anthropic')
    def test_initialization_without_base_url(self, mock_anthropic):
        """Test AIGenerator initialization without base_url."""
        # Create instance without base_url
        ai_gen = AIGenerator(
            api_key=self.api_key,
            model=self.model
        )
        
        # Verify Anthropic client was created with only api_key
        mock_anthropic.assert_called_once_with(api_key=self.api_key)
    
    def test_generate_response_without_tools(self):
        """Test generate_response works without tools."""
        # Mock the client response
        mock_response = Mock()
        mock_response.stop_reason = "end_turn"
        mock_response.content = [Mock(text="Direct response without tools")]
        
        self.ai_generator.client.messages.create.return_value = mock_response
        
        # Generate response
        result = self.ai_generator.generate_response(
            query="General knowledge question"
        )
        
        # Verify correct API call was made
        expected_params = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 800,
            "messages": [{"role": "user", "content": "General knowledge question"}],
            "system": self.ai_generator.SYSTEM_PROMPT
        }
        
        self.ai_generator.client.messages.create.assert_called_once_with(**expected_params)
        
        # Verify result
        assert result == "Direct response without tools"
    
    def test_generate_response_with_conversation_history(self):
        """Test generate_response includes conversation history."""
        # Mock the client response
        mock_response = Mock()
        mock_response.stop_reason = "end_turn"
        mock_response.content = [Mock(text="Response with history")]
        
        self.ai_generator.client.messages.create.return_value = mock_response
        
        # Generate response with history
        history = "User: Previous question\nAssistant: Previous answer"
        result = self.ai_generator.generate_response(
            query="Follow-up question",
            conversation_history=history
        )
        
        # Verify system prompt includes history
        expected_system = f"{self.ai_generator.SYSTEM_PROMPT}\n\nPrevious conversation:\n{history}"
        
        call_args = self.ai_generator.client.messages.create.call_args
        assert call_args[1]["system"] == expected_system
        
        # Verify result
        assert result == "Response with history"
    
    def test_generate_response_with_tools_no_tool_use(self):
        """Test generate_response with tools but AI doesn't use them."""
        # Mock tools and tool manager
        mock_tools = [{"name": "search_course_content", "description": "Search tool"}]
        mock_tool_manager = Mock()
        
        # Mock the client response - AI doesn't use tools
        mock_response = Mock()
        mock_response.stop_reason = "end_turn"
        mock_response.content = [Mock(text="I can answer from my knowledge")]
        
        self.ai_generator.client.messages.create.return_value = mock_response
        
        # Generate response
        result = self.ai_generator.generate_response(
            query="General knowledge question",
            tools=mock_tools,
            tool_manager=mock_tool_manager
        )
        
        # Verify tools were included in API call
        call_args = self.ai_generator.client.messages.create.call_args
        assert "tools" in call_args[1]
        assert call_args[1]["tools"] == mock_tools
        assert call_args[1]["tool_choice"] == {"type": "auto"}
        
        # Verify tool manager was not called
        mock_tool_manager.execute_tool.assert_not_called()
        
        # Verify result
        assert result == "I can answer from my knowledge"
    
    def test_generate_response_with_tools_and_tool_use(self):
        """Test generate_response with tools and AI uses them."""
        # Mock tools and tool manager
        mock_tools = [{"name": "search_course_content", "description": "Search tool"}]
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Search results found"
        
        # Mock the initial response - AI wants to use tools
        mock_initial_response = Mock()
        mock_initial_response.stop_reason = "tool_use"
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "search_course_content"
        mock_tool_use.id = "tool_123"
        mock_tool_use.input = {"query": "machine learning", "course_name": "AI Course"}
        mock_initial_response.content = [mock_tool_use]
        
        # Mock the final response after tool execution
        mock_final_response = Mock()
        mock_final_response.content = [Mock(text="Based on the search results...")]
        
        # Set up the mock client to return different responses
        self.ai_generator.client.messages.create.side_effect = [
            mock_initial_response,
            mock_final_response
        ]
        
        # Generate response
        result = self.ai_generator.generate_response(
            query="Tell me about machine learning in the AI Course",
            tools=mock_tools,
            tool_manager=mock_tool_manager
        )
        
        # Verify initial API call included tools
        initial_call = self.ai_generator.client.messages.create.call_args_list[0]
        assert "tools" in initial_call[1]
        
        # Verify tool was executed correctly
        mock_tool_manager.execute_tool.assert_called_once_with(
            "search_course_content",
            query="machine learning",
            course_name="AI Course"
        )
        
        # Verify final API call included tool results
        final_call = self.ai_generator.client.messages.create.call_args_list[1]
        assert "tools" not in final_call[1]  # Tools not included in final call
        
        # Verify messages include tool execution
        messages = final_call[1]["messages"]
        assert len(messages) == 3  # user, assistant with tool use, user with tool results
        
        # Verify the tool results message
        tool_results_message = messages[2]
        assert tool_results_message["role"] == "user"
        assert len(tool_results_message["content"]) == 1
        assert tool_results_message["content"][0]["type"] == "tool_result"
        assert tool_results_message["content"][0]["tool_use_id"] == "tool_123"
        assert tool_results_message["content"][0]["content"] == "Search results found"
        
        # Verify result
        assert result == "Based on the search results..."
    
    def test_generate_response_with_multiple_tool_uses(self):
        """Test generate_response handles multiple tool uses in one response."""
        # Mock tools and tool manager
        mock_tools = [{"name": "search_course_content", "description": "Search tool"}]
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.side_effect = [
            "First search results",
            "Second search results"
        ]
        
        # Mock the initial response - AI wants to use multiple tools
        mock_initial_response = Mock()
        mock_initial_response.stop_reason = "tool_use"
        
        # Create two tool use blocks
        mock_tool_use1 = Mock()
        mock_tool_use1.type = "tool_use"
        mock_tool_use1.name = "search_course_content"
        mock_tool_use1.id = "tool_123"
        mock_tool_use1.input = {"query": "neural networks", "course_name": "AI Course"}
        
        mock_tool_use2 = Mock()
        mock_tool_use2.type = "tool_use"
        mock_tool_use2.name = "search_course_content"
        mock_tool_use2.id = "tool_456"
        mock_tool_use2.input = {"query": "deep learning", "course_name": "AI Course"}
        
        mock_initial_response.content = [mock_tool_use1, mock_tool_use2]
        
        # Mock the final response after tool execution
        mock_final_response = Mock()
        mock_final_response.content = [Mock(text="Combined search results...")]
        
        # Set up the mock client to return different responses
        self.ai_generator.client.messages.create.side_effect = [
            mock_initial_response,
            mock_final_response
        ]
        
        # Generate response
        result = self.ai_generator.generate_response(
            query="Tell me about neural networks and deep learning",
            tools=mock_tools,
            tool_manager=mock_tool_manager
        )
        
        # Verify both tools were executed
        assert mock_tool_manager.execute_tool.call_count == 2
        
        # Verify the tool results message includes both results
        final_call = self.ai_generator.client.messages.create.call_args_list[1]
        tool_results_message = final_call[1]["messages"][2]
        assert len(tool_results_message["content"]) == 2
        
        # Verify result
        assert result == "Combined search results..."
    
    def test_generate_response_with_course_specific_question(self):
        """Test generate_response correctly identifies course-specific questions."""
        # Mock tools and tool manager
        mock_tools = [{"name": "search_course_content", "description": "Search tool"}]
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Found course content about Python basics"
        
        # Mock the initial response - AI should use tools for course-specific questions
        mock_initial_response = Mock()
        mock_initial_response.stop_reason = "tool_use"
        mock_tool_use = Mock()
        mock_tool_use.type = "tool_use"
        mock_tool_use.name = "search_course_content"
        mock_tool_use.id = "tool_123"
        mock_tool_use.input = {"query": "Python basics", "course_name": "Programming Course"}
        mock_initial_response.content = [mock_tool_use]
        
        # Mock the final response
        mock_final_response = Mock()
        mock_final_response.content = [Mock(text="Python basics include variables, loops, and functions.")]
        
        self.ai_generator.client.messages.create.side_effect = [
            mock_initial_response,
            mock_final_response
        ]
        
        # Generate response for course-specific question
        result = self.ai_generator.generate_response(
            query="What are the basics of Python in the Programming Course?",
            tools=mock_tools,
            tool_manager=mock_tool_manager
        )
        
        # Verify tool was used
        mock_tool_manager.execute_tool.assert_called_once_with(
            "search_course_content",
            query="Python basics",
            course_name="Programming Course"
        )
        
        # Verify result
        assert result == "Python basics include variables, loops, and functions."
    
    def test_generate_response_with_general_knowledge_question(self):
        """Test generate_response handles general knowledge questions without tools."""
        # Mock tools and tool manager
        mock_tools = [{"name": "search_course_content", "description": "Search tool"}]
        mock_tool_manager = Mock()
        
        # Mock the response - AI should not use tools for general questions
        mock_response = Mock()
        mock_response.stop_reason = "end_turn"
        mock_response.content = [Mock(text="Paris is the capital of France.")]
        
        self.ai_generator.client.messages.create.return_value = mock_response
        
        # Generate response for general knowledge question
        result = self.ai_generator.generate_response(
            query="What is the capital of France?",
            tools=mock_tools,
            tool_manager=mock_tool_manager
        )
        
        # Verify tool was not used
        mock_tool_manager.execute_tool.assert_not_called()
        
        # Verify result
        assert result == "Paris is the capital of France."