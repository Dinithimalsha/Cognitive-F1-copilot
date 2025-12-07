# ============================================================================
# Cognitive F1 2026 Race Co-Pilot - Development Environment Setup
# ============================================================================
# This script automates the development environment setup for Windows
# ============================================================================

param(
    [switch]$SkipDocker,
    [switch]$SkipPython,
    [switch]$Verbose
)

$ErrorActionPreference = "Stop"
$ProjectRoot = "C:\Users\DinithKasthuriarachc\Documents\Projects\Neuro Apex\cognitive-f1-copilot"
$BackendDir = Join-Path $ProjectRoot "backend"
$VenvDir = Join-Path $BackendDir "venv"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Cognitive F1 2026 Race Co-Pilot" -ForegroundColor Cyan
Write-Host "Development Environment Setup" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# ============================================================================
# 1. Check Prerequisites
# ============================================================================

Write-Host "[1/7] Checking prerequisites..." -ForegroundColor Yellow

# Check Python version
try {
    $pythonVersion = python --version 2>&1
    if ($pythonVersion -match "Python (\d+)\.(\d+)") {
        $major = [int]$Matches[1]
        $minor = [int]$Matches[2]
        
        if ($major -lt 3 -or ($major -eq 3 -and $minor -lt 10)) {
            Write-Host "❌ Python 3.10+ required. Found: $pythonVersion" -ForegroundColor Red
            exit 1
        }
        Write-Host "✅ Python version: $pythonVersion" -ForegroundColor Green
    }
} catch {
    Write-Host "❌ Python not found. Please install Python 3.10+" -ForegroundColor Red
    exit 1
}

# Check Docker
if (-not $SkipDocker) {
    try {
        $dockerVersion = docker --version 2>&1
        Write-Host "✅ Docker installed: $dockerVersion" -ForegroundColor Green
    } catch {
        Write-Host "⚠️  Docker not found. Skipping Docker services." -ForegroundColor Yellow
        $SkipDocker = $true
    }
}

# Check Git
try {
    $gitVersion = git --version 2>&1
    Write-Host "✅ Git installed: $gitVersion" -ForegroundColor Green
} catch {
    Write-Host "⚠️  Git not found. Version control will be skipped." -ForegroundColor Yellow
}

Write-Host ""

# ============================================================================
# 2. Create Python Virtual Environment
# ============================================================================

if (-not $SkipPython) {
    Write-Host "[2/7] Creating Python virtual environment..." -ForegroundColor Yellow
    
    Set-Location $BackendDir
    
    if (Test-Path $VenvDir) {
        Write-Host "ℹ️  Virtual environment already exists. Skipping creation." -ForegroundColor Cyan
    } else {
        python -m venv venv
        Write-Host "✅ Virtual environment created" -ForegroundColor Green
    }
    
    # Activate virtual environment
    & "$VenvDir\Scripts\Activate.ps1"
    Write-Host "✅ Virtual environment activated" -ForegroundColor Green
    Write-Host ""
}

# ============================================================================
# 3. Install Python Dependencies
# ============================================================================

if (-not $SkipPython) {
    Write-Host "[3/7] Installing Python dependencies..." -ForegroundColor Yellow
    Write-Host "ℹ️  This may take 5-10 minutes..." -ForegroundColor Cyan
    
    Set-Location $BackendDir
    
    python -m pip install --upgrade pip setuptools wheel
    pip install -r requirements.txt
    
    Write-Host "✅ Python dependencies installed" -ForegroundColor Green
    Write-Host ""
}

# ============================================================================
# 4. Initialize Docker Services
# ============================================================================

if (-not $SkipDocker) {
    Write-Host "[4/7] Starting Docker services..." -ForegroundColor Yellow
    
    Set-Location (Join-Path $ProjectRoot "infrastructure")
    
    # Check if services are already running
    $runningServices = docker-compose ps -q 2>&1
    if ($runningServices) {
        Write-Host "ℹ️  Docker services already running. Restarting..." -ForegroundColor Cyan
        docker-compose down
    }
    
    # Start services in detached mode
    docker-compose up -d
    
    Write-Host "ℹ️  Waiting for services to be healthy (30s)..." -ForegroundColor Cyan
    Start-Sleep -Seconds 30
    
    # Check service health
    $services = docker-compose ps --format json | ConvertFrom-Json
    
    Write-Host "✅ Docker services started:" -ForegroundColor Green
    Write-Host "   - Kafka: http://localhost:9092" -ForegroundColor White
    Write-Host "   - TimescaleDB: localhost:5432" -ForegroundColor White
    Write-Host "   - Redis: localhost:6379" -ForegroundColor White
    Write-Host "   - Ray Dashboard: http://localhost:8265" -ForegroundColor White
    Write-Host ""
} else {
    Write-Host "[4/7] Skipping Docker services..." -ForegroundColor Yellow
    Write-Host ""
}

# ============================================================================
# 5. Create Necessary Directories
# ============================================================================

Write-Host "[5/7] Creating data directories..." -ForegroundColor Yellow

$directories = @(
    "data\raw",
    "data\processed",
    "models\checkpoints",
    "logs"
)

foreach ($dir in $directories) {
    $fullPath = Join-Path $ProjectRoot $dir
    if (-not (Test-Path $fullPath)) {
        New-Item -Path $fullPath -ItemType Directory -Force | Out-Null
    }
    
    # Create .gitkeep files
    $gitkeepPath = Join-Path $fullPath ".gitkeep"
    if (-not (Test-Path $gitkeepPath)) {
        New-Item -Path $gitkeepPath -ItemType File -Force | Out-Null
    }
}

Write-Host "✅ Data directories created" -ForegroundColor Green
Write-Host ""

# ============================================================================
# 6. Initialize Git Repository
# ============================================================================

Write-Host "[6/7] Initializing Git repository..." -ForegroundColor Yellow

Set-Location $ProjectRoot

if (Test-Path ".git") {
    Write-Host "ℹ️  Git repository already initialized" -ForegroundColor Cyan
} else {
    git init
    git add .
    git commit -m "Initial commit: Project structure and foundation"
    Write-Host "✅ Git repository initialized" -ForegroundColor Green
}

Write-Host ""

# ============================================================================
# 7. Run Health Checks
# ============================================================================

Write-Host "[7/7] Running health checks..." -ForegroundColor Yellow

$healthStatus = @{
    "Python Environment" = $false
    "Docker Services" = $false
    "Git Repository" = $false
}

# Python check
Set-Location $BackendDir
& "$VenvDir\Scripts\Activate.ps1"
try {
    $importCheck = python -c "import torch; import ray; import gymnasium; print('OK')" 2>&1
    if ($importCheck -match "OK") {
        $healthStatus["Python Environment"] = $true
    }
} catch {
    # Silent failure
}

# Docker check
if (-not $SkipDocker) {
    Set-Location (Join-Path $ProjectRoot "infrastructure")
    $kafkaHealth = docker-compose exec -T kafka kafka-broker-api-versions --bootstrap-server localhost:9092 2>&1
    if ($kafkaHealth -match "broker" -or $LASTEXITCODE -eq 0) {
        $healthStatus["Docker Services"] = $true
    }
}

# Git check
Set-Location $ProjectRoot
if (Test-Path ".git") {
    $healthStatus["Git Repository"] = $true
}

# Display results
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Health Check Results" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

foreach ($component in $healthStatus.Keys) {
    $status = $healthStatus[$component]
    if ($status) {
        Write-Host "✅ $component" -ForegroundColor Green
    } else {
        Write-Host "❌ $component" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Setup Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Next Steps:" -ForegroundColor Yellow
Write-Host "1. Activate Python environment: .\backend\venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "2. Run tests: cd backend && pytest tests/" -ForegroundColor White
Write-Host "3. Start backend API: uvicorn src.api.main:app --reload" -ForegroundColor White
Write-Host "4. Open Unreal Engine: frontend\CognitiveF1Copilot.uproject" -ForegroundColor White
Write-Host ""
Write-Host "Documentation: README.md" -ForegroundColor Cyan
Write-Host ""

Set-Location $ProjectRoot
