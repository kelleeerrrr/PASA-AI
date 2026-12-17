"""
Data loader for PASA marketplace items.
Loads sample data from JSON or creates sample items based on seeded PASA data.
"""

from dataclasses import dataclass
from typing import List, Optional
from enum import Enum


class ListingType(Enum):
    SELL = "sell"
    SWAP = "swap"
    FREE = "free"


class ItemStatus(Enum):
    ACTIVE = "active"
    GIVEN = "given"
    SWAPPED = "swapped"
    SOLD = "sold"


@dataclass
class Item:
    """Represents a PASA marketplace item."""
    id: str
    title: str
    description: str
    category: str
    course: str
    year: str
    condition: str
    owner_name: str
    owner_id: Optional[str] = None
    type: ListingType = ListingType.SELL
    price: float = 0.0
    worth: float = 0.0
    swap_for: Optional[str] = None
    mine: bool = False
    status: ItemStatus = ItemStatus.ACTIVE

    def get_combined_text(self) -> str:
        """Combine title and description for text analysis."""
        return f"{self.title} {self.description}"

    def to_dict(self) -> dict:
        """Convert item to dictionary."""
        return {
            'id': self.id,
            'title': self.title,
            'description': self.description,
            'category': self.category,
            'course': self.course,
            'year': self.year,
            'condition': self.condition,
            'owner_name': self.owner_name,
            'owner_id': self.owner_id,
            'type': self.type.value,
            'price': self.price,
            'worth': self.worth,
            'swap_for': self.swap_for,
            'mine': self.mine,
            'status': self.status.value,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'Item':
        """Create item from dictionary."""
        return cls(
            id=data['id'],
            title=data['title'],
            description=data['description'],
            category=data['category'],
            course=data['course'],
            year=data['year'],
            condition=data['condition'],
            owner_name=data['owner_name'],
            owner_id=data.get('owner_id'),
            type=ListingType(data.get('type', 'sell')),
            price=data.get('price', 0.0),
            worth=data.get('worth', 0.0),
            swap_for=data.get('swap_for'),
            mine=data.get('mine', False),
            status=ItemStatus(data.get('status', 'active')),
        )


def load_sample_data() -> List[Item]:
    """
    Load sample PASA marketplace items based on the seeded data from supabase/seed.sql.
    These are the actual items that would be in the PASA database.
    """
    return [
        Item(
            id="item_001",
            title="Engineering drafting set",
            description="Complete set: T-square, triangles, compass, scale. Used for one semester.",
            category="Drafting tools",
            course="BSCS",
            year="1st year",
            condition="Like new",
            owner_name="Lloyd",
            owner_id="u1",
            type=ListingType.FREE,
            price=0.0,
            worth=1200.0,
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="item_002",
            title="Lab gown (size M)",
            description="Washed and ironed. Name tag area is clean.",
            category="Lab gowns",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Lloyd",
            owner_id="u1",
            type=ListingType.SWAP,
            price=0.0,
            worth=400.0,
            swap_for="Lab gown size L, or a scientific calculator",
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="item_003",
            title="Surveying field book",
            description="Engineering surveying field book with unused pages. For civil engineering and land surveying courses.",
            category="Textbooks",
            course="BSCS",
            year="3rd year",
            condition="Fair",
            owner_name="Lloyd",
            owner_id="u1",
            type=ListingType.SELL,
            price=80.0,
            worth=150.0,
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="item_004",
            title="Calculus textbook (Stewart)",
            description="Few highlights in chapters 1 to 3. No torn pages.",
            category="Textbooks",
            course="BSIT",
            year="1st year",
            condition="Good",
            owner_name="Rjay",
            owner_id="u2",
            type=ListingType.SELL,
            price=350.0,
            worth=900.0,
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="item_005",
            title="Casio fx-991EX",
            description="Works perfectly. Includes cover.",
            category="Calculators",
            course="BSIT",
            year="3rd year",
            condition="Like new",
            owner_name="Rjay",
            owner_id="u2",
            type=ListingType.SELL,
            price=600.0,
            worth=1300.0,
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="item_006",
            title="Data Structures book",
            description="Computer science data structures and algorithms textbook. Covers linked lists, trees, graphs, sorting, and searching algorithms for programming.",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="New",
            owner_name="Rjay",
            owner_id="u2",
            type=ListingType.SWAP,
            price=0.0,
            worth=1100.0,
            swap_for="Database Systems or Operating Systems textbook",
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="item_007",
            title="PE uniform set",
            description="Shirt and jogging pants, size L.",
            category="Uniforms",
            course="BSIT",
            year="1st year",
            condition="Fair",
            owner_name="Dhan",
            owner_id="u3",
            type=ListingType.FREE,
            price=0.0,
            worth=500.0,
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="item_008",
            title="Systems Analysis reviewer",
            description="Printed and bound, with answer keys.",
            category="Textbooks",
            course="BSIT",
            year="3rd year",
            condition="Good",
            owner_name="Dhan",
            owner_id="u3",
            type=ListingType.SELL,
            price=120.0,
            worth=250.0,
            mine=False,
            status=ItemStatus.ACTIVE,
        ),
    ]
