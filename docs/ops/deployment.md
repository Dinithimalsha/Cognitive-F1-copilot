# Deployment Guide

## Prerequisites
*   **Python 3.10+**
*   **Node.js 18+** (for Frontend)
*   **Docker** (Optional, for containerized deployment)

## Local Development Setup

### 1. Backend Setup
1.  Navigate to the backend directory:
    ```bash
    cd backend
    ```
2.  Create a virtual environment:
    ```bash
    python -m venv venv
    .\venv\Scripts\activate  # Windows
    # source venv/bin/activate # Linux/Mac
    ```
3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
4.  Run the server:
    ```bash
    python -m src.api.server
    ```
    The API will be available at `http://localhost:8000`.

### 2. Frontend Setup
1.  Navigate to the frontend directory:
    ```bash
    cd frontend
    ```
2.  Install dependencies:
    ```bash
    npm install
    ```
3.  Run the development server:
    ```bash
    npm run dev
    ```
    The dashboard will be available at `http://localhost:3000`.

## Docker Deployment

1.  Build the containers:
    ```bash
    docker-compose build
    ```
2.  Start the system:
    ```bash
    docker-compose up -d
    ```

## Verification
To verify the system is running correctly:
1.  Open `http://localhost:8000/api/health` -> Should return `{"status": "online"}`.
2.  Open `http://localhost:3000` -> Dashboard should load and show "System Online".
