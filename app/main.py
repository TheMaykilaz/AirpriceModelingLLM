"""
FastAPI main application
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.database import engine, Base
from app import training, predict, schema, monitor

# Create database tables
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Booking Prediction API",
    description="API for training and predicting airline booking completion",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(training.router)
app.include_router(predict.router)
app.include_router(schema.router)
app.include_router(monitor.router)


@app.get("/")
def root():
    """Root endpoint"""
    return {
        "message": "Booking Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "train": "/train-model (POST)",
            "predict": "/predict (POST)",
            "monitor": "/monitor (GET) - Generate monitoring dashboard",
            "monitor_save": "/monitor/save (GET) - Save monitoring dashboard to file",
            "schema": "/schema (GET) - Get database structure",
            "schema_table": "/schema/{table_name} (GET) - Get specific table structure",
            "docs": "/docs"
        }
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

