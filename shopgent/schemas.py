"""Pydantic schemas and shared workflow state."""
from typing import List, Optional
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

class ProductHighlights(BaseModel):
    Camera: Optional[str] = None
    Performance: Optional[str] = None
    Display: Optional[str] = None
    Fast_Charging: Optional[str] = None
class ProductReview(BaseModel):
    title: str = Field(..., description="The product name/title")
    url: Optional[str] = Field(None, description="Source URL")
    content: Optional[str] = Field(None, description="Concise summary of the product")
    pros: Optional[List[str]] = Field(None, description="Pros list")
    cons: Optional[List[str]] = Field(None, description="Cons list")
    highlights: Optional[dict] = Field(None, description="Notable specs/features")
    score: Optional[float] = Field(0.0, description="Numeric score if available, else 0.0")
class ListOfProductReviews(BaseModel):
    products: List[ProductReview] = Field(..., description="List of extracted products")
class SpecsComparison(BaseModel):
    processor: str = Field(..., description="Processor type and model")
    battery: str = Field(..., description="Battery capacity and type")
    camera: str = Field(..., description="Camera specs")
    display: str = Field(..., description="Display specs")
    storage: str = Field(..., description="Storage specs")
class RatingsComparison(BaseModel):
    overall_rating: float = Field(..., description="Overall rating out of 5")
    performance: float = Field(..., description="Performance rating out of 5")
    battery_life: float = Field(..., description="Battery life rating out of 5")
    camera_quality: float = Field(..., description="Camera quality rating out of 5")
    display_quality: float = Field(..., description="Display quality rating out of 5")
class Comparison(BaseModel):
    product_name: str = Field(..., description="Name of the product")
    specs_comparison: SpecsComparison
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
