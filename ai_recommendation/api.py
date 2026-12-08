"""
FastAPI backend for PASA AI Recommendation System.
Provides REST API endpoints for item recommendations.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

try:
    from .recommender import ItemRecommender, get_sbert_model
    from .data_loader import Item, ListingType, ItemStatus
except ImportError:
    from recommender import ItemRecommender, get_sbert_model
    from data_loader import Item, ListingType, ItemStatus


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager to pre-load the SBERT model on startup.
    This ensures the first API request is fast.
    """
    # Load SBERT model on startup
    get_sbert_model()
    yield
    # Cleanup (if needed) goes here


app = FastAPI(
    title="PASA Recommendation API",
    description="AI-based item recommendations using Sentence-BERT (SBERT) and cosine similarity",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware for local development
# Allows Flutter web app to make requests to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For local development only
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,  # Must be False when using wildcard origins
)


class ListingTypeEnum(str, Enum):
    """Listing type enum matching Flutter's ListingType."""
    SELL = "sell"
    SWAP = "swap"
    FREE = "free"


class ItemStatusEnum(str, Enum):
    """Item status enum matching Flutter's ItemStatus."""
    ACTIVE = "active"
    GIVEN = "given"
    SWAPPED = "swapped"
    SOLD = "sold"


class MarketplaceItem(BaseModel):
    """Marketplace item model for API input."""
    id: str
    title: str
    description: str
    category: str
    course: str
    year: str
    condition: str
    owner_name: str
    owner_id: Optional[str] = None
    type: ListingTypeEnum
    price: float = 0.0
    worth: float = 0.0
    swap_for: Optional[str] = None
    mine: bool = False
    status: ItemStatusEnum = ItemStatusEnum.ACTIVE


class RecommendationRequest(BaseModel):
    """Request model for recommendation endpoint."""
    user_id: Optional[str] = None
    user_interest: str = Field(default="", description="User's search interest (can be empty if history is provided)")
    search_history: Optional[str] = Field(None, description="User's recent search history")
    viewed_items: Optional[str] = Field(None, description="User's recently viewed item details")
    user_course: Optional[str] = None
    user_year: Optional[str] = None
    preferred_type: Optional[str] = Field(None, pattern="^(sell|swap|free)$", description="Preferred listing type: sell, swap, or free")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of recommendations to return")
    marketplace_items: List[MarketplaceItem] = Field(..., min_length=1, description="Current marketplace listings")


class SimilarItemsRequest(BaseModel):
    """Request model for similar-items endpoint."""
    reference_item_id: str = Field(..., description="ID of the item to find similar items for")
    user_id: Optional[str] = Field(None, description="User's ID to exclude their own items")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of similar items to return")
    marketplace_items: List[MarketplaceItem] = Field(..., min_length=1, description="Current marketplace listings")


class RecommendationResponse(BaseModel):
    """Response model for a single recommendation."""
    item_id: str
    rank: int
    similarity_score: float
    recommendation_type: str = Field(..., description="Either 'text_match' or 'fallback'")


def convert_to_item(marketplace_item: MarketplaceItem) -> Item:
    """Convert MarketplaceItem API model to internal Item dataclass."""
    return Item(
        id=marketplace_item.id,
        title=marketplace_item.title,
        description=marketplace_item.description,
        category=marketplace_item.category,
        course=marketplace_item.course,
        year=marketplace_item.year,
        condition=marketplace_item.condition,
        owner_name=marketplace_item.owner_name,
        owner_id=marketplace_item.owner_id,
        type=ListingType(marketplace_item.type.value),
        price=marketplace_item.price,
        worth=marketplace_item.worth,
        swap_for=marketplace_item.swap_for,
        mine=marketplace_item.mine,
        status=ItemStatus(marketplace_item.status.value)
    )


@app.post("/recommend", response_model=List[RecommendationResponse])
def recommend(request: RecommendationRequest):
    """
    Generate item recommendations based on user interest and profile.
    
    Args:
        request: RecommendationRequest containing user profile and marketplace items
    
    Returns:
        List of recommendations with item_id, rank, similarity_score, and recommendation_type
    """
    try:
        # Convert marketplace items to internal Item model
        items = [convert_to_item(item) for item in request.marketplace_items]
        
        # Create recommender with current marketplace items
        recommender = ItemRecommender(items)
        
        # Convert preferred_type if provided
        preferred_type = None
        if request.preferred_type:
            preferred_type = ListingType(request.preferred_type)
        
        # Get recommendations with explicit history weighting
        recommendations, _ = recommender.recommend(
            user_interest=request.user_interest,
            search_history=request.search_history,
            viewed_items=request.viewed_items,
            user_course=request.user_course,
            user_year=request.user_year,
            user_id=request.user_id,
            preferred_type=preferred_type,
            top_k=request.top_k,
            category_boost=True,
            course_boost=True
        )
        
        # Convert to response format
        response = []
        for rec in recommendations:
            response.append(RecommendationResponse(
                item_id=rec.item.id,
                rank=rec.rank,
                similarity_score=rec.similarity_score,
                recommendation_type="text_match" if rec.similarity_score > 0 else "fallback"
            ))
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recommendation error: {str(e)}")


@app.post("/similar-items", response_model=List[RecommendationResponse])
def similar_items(request: SimilarItemsRequest):
    """
    Find items similar to a specific reference item.
    
    Args:
        request: SimilarItemsRequest containing reference item ID and marketplace items
    
    Returns:
        List of similar items with item_id, rank, similarity_score, and recommendation_type
    """
    try:
        # Convert marketplace items to internal Item model
        items = [convert_to_item(item) for item in request.marketplace_items]
        
        # Create recommender with current marketplace items
        recommender = ItemRecommender(items)
        
        # Get similar items using the existing function
        recommendations, _ = recommender.recommend_similar_to_item(
            reference_item_id=request.reference_item_id,
            user_id=request.user_id,
            top_k=request.top_k
        )
        
        # Convert to response format
        response = []
        for rec in recommendations:
            response.append(RecommendationResponse(
                item_id=rec.item.id,
                rank=rec.rank,
                similarity_score=rec.similarity_score,
                recommendation_type="text_match" if rec.similarity_score > 0 else "fallback"
            ))
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Similar items error: {str(e)}")


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "PASA Recommendation API"}


@app.get("/")
def root():
    """Root endpoint with API information."""
    return {
        "name": "PASA Recommendation API",
        "version": "1.0.0",
        "description": "AI-based item recommendations using Sentence-BERT (SBERT) and cosine similarity",
        "endpoints": {
            "POST /recommend": "Generate item recommendations based on user interest",
            "POST /similar-items": "Find items similar to a specific reference item",
            "GET /health": "Health check"
        }
    }
