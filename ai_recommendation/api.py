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
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from .gbfs_recommender import GBFSRecommender
    from .data_loader import Item, ListingType, ItemStatus
except ImportError:
    from gbfs_recommender import GBFSRecommender
    from data_loader import Item, ListingType, ItemStatus


app = FastAPI(
    title="PASA Recommendation API",
    description="AI-based item recommendations using Greedy Best-First Search (GBFS)",
    version="2.0.0"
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


class InteractionRecord(BaseModel):
    """Structured interaction record for a single item interaction."""
    id: Optional[str] = Field(None, description="Item ID (optional for search records)")
    title: Optional[str] = Field(None, description="Item title")
    description: Optional[str] = Field(None, description="Item description")
    category: Optional[str] = Field(None, description="Item category")
    course: Optional[str] = Field(None, description="Item course")
    year: Optional[str] = Field(None, description="Item year")
    query: Optional[str] = Field(None, description="Search query (for search records)")
    timestamp: Optional[str] = Field(None, description="Interaction timestamp (ISO 8601)")


class RecommendationRequest(BaseModel):
    """Request model for recommendation endpoint."""
    user_id: Optional[str] = None
    user_interest: str = Field(default="", description="User's search interest (can be empty if history is provided)")
    search_history: Optional[str] = Field(None, description="User's recent search history (legacy string format)")
    viewed_items: Optional[str] = Field(None, description="User's recently viewed item details (legacy string format)")
    saved_items: Optional[List[dict]] = Field(None, description="List of saved item records with id, title, description, category, course, year, type")
    # New structured interaction records
    search_history_structured: Optional[List[InteractionRecord]] = Field(None, description="Structured search history records")
    viewed_items_structured: Optional[List[InteractionRecord]] = Field(None, description="Structured viewed item records")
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
    Generate item recommendations based on user interest and profile using GBFS.
    
    Args:
        request: RecommendationRequest containing user profile and marketplace items
    
    Returns:
        List of recommendations with item_id, rank, similarity_score, and recommendation_type
    """
    logger.info("=== DEBUG: /recommend endpoint received ===")
    logger.info(f"user_interest: '{request.user_interest}'")
    logger.info(f"search_history: {request.search_history}")
    logger.info(f"viewed_items: {request.viewed_items}")
    logger.info(f"saved_items count: {len(request.saved_items) if request.saved_items else 0}")
    logger.info(f"search_history_structured count: {len(request.search_history_structured) if request.search_history_structured else 0}")
    logger.info(f"viewed_items_structured count: {len(request.viewed_items_structured) if request.viewed_items_structured else 0}")
    
    if request.search_history_structured:
        for i, rec in enumerate(request.search_history_structured):
            logger.info(f"  search_structured[{i}]: query='{rec.query}'")
    
    if request.viewed_items_structured:
        for i, rec in enumerate(request.viewed_items_structured):
            logger.info(f"  viewed_structured[{i}]: title='{rec.title}', category='{rec.category}'")
    
    if request.saved_items:
        for i, item in enumerate(request.saved_items):
            logger.info(f"  saved[{i}]: title='{item.get('title')}', category='{item.get('category')}'")
    
    logger.info(f"user_id: {request.user_id}")
    logger.info(f"user_course: {request.user_course}")
    logger.info(f"user_year: {request.user_year}")
    logger.info(f"preferred_type: {request.preferred_type}")
    logger.info(f"top_k: {request.top_k}")
    logger.info(f"marketplace_items count: {len(request.marketplace_items)}")
    logger.info("=== END DEBUG request ===")
    
    try:
        # Convert marketplace items to internal Item model
        items = [convert_to_item(item) for item in request.marketplace_items]
        
        # Create GBFS recommender with current marketplace items
        recommender = GBFSRecommender(items)
        
        # Convert preferred_type if provided
        preferred_type = None
        if request.preferred_type:
            preferred_type = ListingType(request.preferred_type)
        
        # Convert structured interaction records to dict format for GBFS
        search_history_structured = None
        if request.search_history_structured:
            search_history_structured = [rec.model_dump() for rec in request.search_history_structured]
        
        viewed_items_structured = None
        if request.viewed_items_structured:
            viewed_items_structured = [rec.model_dump() for rec in request.viewed_items_structured]
        
        # Get recommendations using GBFS
        recommendations, stats = recommender.recommend(
            user_interest=request.user_interest,
            search_history=request.search_history,
            viewed_items=request.viewed_items,
            saved_items=request.saved_items,
            search_history_structured=search_history_structured,
            viewed_items_structured=viewed_items_structured,
            user_course=request.user_course,
            user_year=request.user_year,
            user_id=request.user_id,
            preferred_type=preferred_type,
            top_k=request.top_k
        )
        
        logger.info("=== DEBUG: GBFS results ===")
        logger.info(f"Recommendations count: {len(recommendations)}")
        for i, rec in enumerate(recommendations[:10]):
            logger.info(f"  [{i}] item_id='{rec.item.id}', title='{rec.item.title}', category='{rec.item.category}', course='{rec.item.course}', year='{rec.item.year}', score={rec.similarity_score:.4f}")
        logger.info(f"Search stats: nodes_generated={stats.nodes_generated}, nodes_popped={stats.nodes_popped}, unique_nodes_visited={stats.unique_nodes_visited}")
        logger.info("=== END DEBUG results ===")
        
        # Convert to response format
        # similarity_score now represents heuristic relevance score
        response = []
        for rec in recommendations:
            response.append(RecommendationResponse(
                item_id=rec.item.id,
                rank=rec.rank,
                similarity_score=rec.similarity_score,
                recommendation_type="heuristic_match"
            ))
        
        return response
        
    except Exception as e:
        logger.error(f"Recommendation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Recommendation error: {str(e)}")


@app.post("/similar-items", response_model=List[RecommendationResponse])
def similar_items(request: SimilarItemsRequest):
    """
    Find items similar to a specific reference item using GBFS.
    
    Args:
        request: SimilarItemsRequest containing reference item ID and marketplace items
    
    Returns:
        List of similar items with item_id, rank, similarity_score, and recommendation_type
    """
    try:
        # Convert marketplace items to internal Item model
        items = [convert_to_item(item) for item in request.marketplace_items]
        
        # Create GBFS recommender with current marketplace items
        recommender = GBFSRecommender(items)
        
        # Get similar items using GBFS
        recommendations, stats = recommender.recommend_similar_to_item(
            reference_item_id=request.reference_item_id,
            user_id=request.user_id,
            top_k=request.top_k
        )
        
        # Convert to response format
        # similarity_score now represents heuristic relevance score
        response = []
        for rec in recommendations:
            response.append(RecommendationResponse(
                item_id=rec.item.id,
                rank=rec.rank,
                similarity_score=rec.similarity_score,
                recommendation_type="heuristic_match"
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
        "version": "2.0.0",
        "description": "AI-based item recommendations using Greedy Best-First Search (GBFS)",
        "endpoints": {
            "POST /recommend": "Generate item recommendations based on user interest using GBFS",
            "POST /similar-items": "Find items similar to a specific reference item using GBFS",
            "GET /health": "Health check"
        }
    }
