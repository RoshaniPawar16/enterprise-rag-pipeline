#!/bin/bash
# ============================================
# Enterprise RAG Pipeline - Setup Script
# ============================================

set -e

echo "==================================="
echo "Enterprise RAG Pipeline Setup"
echo "==================================="

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

check_prerequisites() {
    echo -e "${YELLOW}Checking prerequisites...${NC}"

    if ! command -v docker &> /dev/null; then
        echo -e "${RED}Docker is not installed. Please install Docker first.${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ Docker installed${NC}"

    if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
        echo -e "${RED}Docker Compose is not installed. Please install Docker Compose.${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ Docker Compose installed${NC}"

    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
        echo -e "${GREEN}✓ Python ${PYTHON_VERSION} installed${NC}"
    else
        echo -e "${YELLOW}⚠ Python 3 not found (optional for Docker-only setup)${NC}"
    fi
}

setup_env() {
    echo -e "${YELLOW}Setting up environment...${NC}"

    if [ ! -f .env ]; then
        cp .env.example .env
        echo -e "${GREEN}✓ Created .env from .env.example${NC}"
        echo -e "${YELLOW}⚠ Edit .env and add your OPENAI_API_KEY (or configure Ollama)${NC}"
    else
        echo -e "${GREEN}✓ .env already exists${NC}"
    fi
}

start_services() {
    echo -e "${YELLOW}Starting services...${NC}"

    if docker compose version &> /dev/null; then
        COMPOSE_CMD="docker compose"
    else
        COMPOSE_CMD="docker-compose"
    fi

    echo "Starting Qdrant, MinIO, RAG API, and Streamlit UI..."
    $COMPOSE_CMD up -d

    echo -e "${GREEN}✓ All services started${NC}"
}

print_info() {
    echo ""
    echo "==================================="
    echo -e "${GREEN}Setup Complete!${NC}"
    echo "==================================="
    echo ""
    echo "Access the services at:"
    echo "  - Streamlit UI: http://localhost:8501"
    echo "  - RAG API:      http://localhost:8000/docs"
    echo "  - Qdrant:       http://localhost:6333"
    echo "  - MinIO:        http://localhost:9001  (minioadmin/minioadmin)"
    echo ""
    echo "Next steps:"
    echo "  1. Open http://localhost:8501 and go to the Documents tab"
    echo "  2. Upload sample_data/company_handbook.txt and click 'Upload & Process'"
    echo "  3. Ask questions in the Chat tab"
    echo ""
    echo "For local Python development:"
    echo "  pip install -r requirements.txt"
    echo "  pytest tests/ -v"
    echo ""
}

main() {
    check_prerequisites
    setup_env

    read -p "Start Docker services now? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        start_services
    fi

    print_info
}

main "$@"
