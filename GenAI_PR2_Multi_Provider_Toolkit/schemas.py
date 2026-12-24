"""
schemas.py
Pydantic v2 models for validated structured outputs across PR 2 Tasks 4-9.

Author: Krish Desai (GRID: 10061)
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


# ------------------------------------------------------------------------------
# Task 4: Messy Notes -> Structured JSON
# ------------------------------------------------------------------------------
class CleanNotes(BaseModel):
    title: str = Field(..., min_length=3, description="Short clear title for the notes")
    summary: str = Field(..., min_length=10, description="2-3 sentence summary")
    action_items: List[str] = Field(..., min_length=1, description="List of concrete action items")


# ------------------------------------------------------------------------------
# Task 6: Sentiment Analysis Model
# ------------------------------------------------------------------------------
class SentimentResult(BaseModel):
    label: Literal["positive", "negative", "neutral"] = Field(..., description="Overall sentiment")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score from 0.0 to 1.0")
    reasons: List[str] = Field(..., min_length=1, max_length=4, description="Short reasons supporting the label")


# ------------------------------------------------------------------------------
# Task 7 (Project 1): WhatsApp Reply Assistant
# ------------------------------------------------------------------------------
class ReplyOption(BaseModel):
    style: str = Field(..., description="Short label for this reply option, e.g. Warm, Direct, Polite")
    reply_text: str = Field(..., min_length=2, description="Ready-to-send WhatsApp reply")


class WhatsAppReplyResponse(BaseModel):
    incoming_sentiment: Literal["positive", "negative", "neutral"]
    sentiment_reason: str = Field(..., min_length=3)
    replies: List[ReplyOption] = Field(..., min_length=3, max_length=3, description="Exactly 3 reply options")


# ------------------------------------------------------------------------------
# Task 7 (Project 2): Notes Quiz Maker
# ------------------------------------------------------------------------------
class MCQQuestion(BaseModel):
    question: str = Field(..., min_length=8)
    options: List[str] = Field(..., min_length=4, max_length=4, description="Exactly 4 answer choices")
    correct_index: int = Field(..., ge=0, le=3, description="Index 0-3 of the right option")
    explanation: str = Field(..., min_length=5, description="Brief explanation grounded in the notes")


class QuizResponse(BaseModel):
    topic: str = Field(..., min_length=2)
    questions: List[MCQQuestion] = Field(..., min_length=1)


# ------------------------------------------------------------------------------
# Task 8: Story Image Creator (Chained Storyboard)
# ------------------------------------------------------------------------------
class StoryScene(BaseModel):
    scene_number: int = Field(..., ge=1, le=4)
    title: str = Field(..., min_length=2)
    narration: str = Field(..., min_length=10, description="2-3 sentences of story narration")
    image_prompt: str = Field(..., min_length=15, description="Detailed visual prompt including consistent character description")


class StoryPlan(BaseModel):
    title: str = Field(..., min_length=3)
    style: str = Field(..., min_length=2)
    character_description: str = Field(..., min_length=10, description="Consistent visual description reused across all scenes")
    scenes: List[StoryScene] = Field(..., min_length=3, max_length=4)


# ------------------------------------------------------------------------------
# Task 9 (Project 3): Invoice Extractor with Math Integrity Validators
# ------------------------------------------------------------------------------
class InvoiceLineItem(BaseModel):
    description: str = Field(..., min_length=1)
    quantity: float = Field(..., gt=0)
    unit_price: float = Field(..., ge=0)
    line_total: float = Field(..., ge=0)


class Invoice(BaseModel):
    vendor: str = Field(..., min_length=1)
    invoice_number: str = Field(..., min_length=1)
    date: str = Field(..., min_length=4, description="Invoice date as written or YYYY-MM-DD")
    currency: str = Field(default="USD", min_length=1, max_length=10)
    line_items: List[InvoiceLineItem] = Field(..., min_length=1)
    subtotal: float = Field(..., ge=0)
    tax: float = Field(..., ge=0)
    total: float = Field(..., ge=0)
    needs_human_review: bool = Field(default=False)
    review_notes: Optional[str] = Field(default=None)

    @field_validator("currency")
    @classmethod
    def clean_currency(cls, v):
        return str(v).strip().upper()

    @model_validator(mode="after")
    def check_invoice_math(self):
        """
        Verify two accounting rules within +/- 0.01:
        1. Sum of line_items.line_total == subtotal
        2. subtotal + tax == total
        """
        lines_sum = round(sum(item.line_total for item in self.line_items), 2)
        if abs(lines_sum - round(self.subtotal, 2)) > 0.01:
            raise ValueError(
                f"Line items sum ({lines_sum:.2f}) does not match subtotal ({self.subtotal:.2f})."
            )
        expected_total = round(self.subtotal + self.tax, 2)
        if abs(expected_total - round(self.total, 2)) > 0.01:
            raise ValueError(
                f"subtotal ({self.subtotal:.2f}) + tax ({self.tax:.2f}) = {expected_total:.2f}, "
                f"which does not match total ({self.total:.2f})."
            )
        return self
