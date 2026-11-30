"""Pydantic schemas and shared workflow state."""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

class ProductHighlights(BaseModel):
    Camera: Optional[str] = None
    Performance: Optional[str] = None
    Display: Optional[str] = None
    Fast_Charging: Optional[str] = None
class ProductSource(BaseModel):
    title: Optional[str] = Field(None, description="Title of a supplied source that explicitly discusses this product")
    url: str = Field(..., description="Exact URL of a supplied source that explicitly discusses this product")
    evidence: Optional[str] = Field(None, description="Brief source text supporting product details")
class MarketplaceRating(BaseModel):
    source_url: str = Field(..., description="Exact Amazon.in or Flipkart URL stating this exact product's buyer rating")
    rating: float = Field(..., gt=0, description="Exact buyer rating shown by this retailer")
    scale: float = Field(..., gt=0, description="Maximum value in the retailer rating scale")
    review_count: int = Field(..., gt=0, description="Exact buyer review count shown by this retailer")
class MarketplaceListing(BaseModel):
    marketplace: str
    listing_url: Optional[str] = None
    current_price: Optional[float] = Field(None, ge=0)
    currency: str = "INR"
    mrp: Optional[float] = Field(None, ge=0)
    discount_percent: Optional[float] = Field(None, ge=0, le=100)
    rating: Optional[float] = Field(None, ge=0, le=5)
    rating_scale: Optional[float] = None
    ratings_count: Optional[int] = Field(None, ge=0)
    reviews_count: Optional[int] = Field(None, ge=0)
    seller: Optional[str] = None
    availability: str = "unknown"
    last_verified_at: str
    source_title: Optional[str] = None
    data_source: str = "Tavily web search result"
class ProductReview(BaseModel):
    title: str = Field(..., description="The product name/title")
    url: Optional[str] = Field(None, description="Source URL")
    sources: Optional[List[ProductSource]] = Field(None, description="All supplied source pages that explicitly discuss this product")
    content: Optional[str] = Field(None, description="Concise summary of the product")
    price: Optional[str] = Field(None, description="Exact price and currency when stated in the source")
    pros: Optional[List[str]] = Field(None, description="Pros list")
    cons: Optional[List[str]] = Field(None, description="Cons list")
    highlights: Optional[dict] = Field(None, description="Notable specs/features")
    score: Optional[float] = Field(None, description="Exact source rating if stated; otherwise null")
    score_scale: Optional[float] = Field(None, description="Maximum value in the source's rating scale, such as 5 or 10; otherwise null")
    score_source_url: Optional[str] = Field(None, description="Exact supplied source URL that states this exact product's rating and review count")
    marketplace_ratings: Optional[List[MarketplaceRating]] = Field(None, description="Separate exact buyer ratings from Amazon.in and/or Flipkart when available")
    where_to_buy: Optional[List[MarketplaceListing]] = Field(None, description="Separate, exact-variant Amazon.in and Flipkart listing details retrieved during this search")
    review_count: Optional[int] = Field(None, description="Exact review count if stated in the source")
class ListOfProductReviews(BaseModel):
    products: List[ProductReview] = Field(..., description="List of extracted products")
class RatingsComparison(BaseModel):
    overall_rating: Optional[float] = Field(None, ge=1, le=5, description="Source-supported overall rating out of 5; null when unavailable")
class Comparison(BaseModel):
    product_name: str = Field(..., description="Name of the product")
    specs_comparison: Dict[str, str] = Field(..., description="Source-supported product attributes relevant to this product category")
    ratings_comparison: RatingsComparison
    reviews_summary: str = Field(..., description="Summary of key points from user reviews")
class BestProduct(BaseModel):
    product_name: str = Field(..., description="Name of the best product")
    justification: str = Field(..., description="Why this is the best choice")
class ProductComparison(BaseModel):
    comparisons: List[Comparison]
    best_product: BestProduct
class EmailRecommendation(BaseModel):
    subject: str
    heading: str
    justification_line: str
class State(TypedDict, total=False):
    query: str
    email: str
    products: List[dict]
    blogs_content: List[dict]
    product_schema: List[dict]
    comparison: List[dict]
    best_product: dict
    youtube_link: Optional[str]
