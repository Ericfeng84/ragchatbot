# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Course Materials RAG (Retrieval-Augmented Generation) System - a full-stack web application that enables users to query course materials and receive intelligent, context-aware responses using semantic search and AI-powered generation.

## Architecture

The system follows a modular RAG architecture with the following core components:

### Backend Architecture (`backend/`)

- **`rag_system.py`** - Main orchestrator that coordinates all components
- **`document_processor.py`** - Handles parsing and chunking of course documents with expected structured format
- **`vector_store.py`** - ChromaDB integration for semantic search and storage
- **`ai_generator.py`** - Anthropic Claude integration for response generation with tool usage
- **`search_tools.py`** - Tool-based search system that enables AI to perform semantic searches
- **`session_manager.py`** - Conversation context management
- **`app.py`** - FastAPI web server with REST API endpoints
- **`models.py`** - Pydantic data models (Course, Lesson, CourseChunk)
- **`config.py`** - Configuration management using dataclasses

### Key Data Flow

1. **Document Processing**: Structured course documents → parsed metadata + chunked content
2. **Vector Storage**: Chunks embedded and stored in ChromaDB with metadata
3. **Query Processing**: User query → AI uses search tools → retrieves relevant chunks → generates contextual response
4. **Tool Integration**: AI can perform semantic searches using registered search tools

## Development Commands

### Environment Setup
```bash
# Install dependencies
uv sync

# Set up environment variables (create .env file)
ANTHROPIC_API_KEY=your_api_key_here
```

### Running the Application
```bash
# Quick start using provided script
chmod +x run.sh
./run.sh

# Manual start
cd backend
uv run uvicorn app:app --reload --port 8000
```

The application will be available at:
- Web Interface: `http://localhost:8000`
- API Documentation: `http://localhost:8000/docs`

## Document Format

Course documents must follow this specific structure:
```
Course Title: [title]
Course Link: [url]
Course Instructor: [instructor]
Lesson 0: [lesson title]
Lesson Link: [url] (optional)
[lesson content...]
Lesson 1: [next lesson title]
[lesson content...]
```

## Configuration

Key settings in `config.py`:
- `CHUNK_SIZE`: 800 characters for text chunks
- `CHUNK_OVERLAP`: 100 characters between chunks
- `MAX_RESULTS`: 5 maximum search results
- `EMBEDDING_MODEL`: "all-MiniLM-L6-v2"
- `ANTHROPIC_MODEL`: "claude-sonnet-4-20250514"

## File Organization

- `docs/` - Course materials directory (auto-created by run.sh)
- `frontend/` - Web interface files
- `backend/` - Python backend code
- `chroma_db/` - Vector database storage (created automatically)

## API Endpoints

- `POST /api/query` - Process queries with session management
- `GET /api/courses` - Get course analytics and statistics
- Static files served from `/` for web interface

## Tool-Based Search System

The AI uses a sophisticated tool system where `CourseSearchTool` in `search_tools.py` enables semantic searching through the vector store. This allows the AI to dynamically search for relevant course materials based on user queries.