"""
Evaluation dataset for PASA AI Recommendation System.

This file contains:
1. A synthetic evaluation catalog with realistic PASA marketplace listings
2. Manually reviewed relevance judgments for evaluation queries

IMPORTANT: 
- The evaluation catalog contains synthetic listings created for evaluation purposes.
- These are NOT real marketplace data from actual users.
- The relevance judgments are manually created by the project team for evaluation.
- These are NOT derived from actual user behavior (clicks, saves, purchases).

Relevance Scale:
- 0 = Not relevant
- 1 = Partially relevant
- 2 = Highly relevant
"""

from dataclasses import dataclass
from typing import List, Dict, Optional

try:
    from ai_recommendation.data_loader import ListingType, ItemStatus
except ImportError:
    from data_loader import ListingType, ItemStatus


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


def load_evaluation_catalog() -> List[Item]:
    """
    Load the synthetic evaluation catalog.
    
    This catalog contains 30 realistic PASA marketplace listings
    across all categories, created specifically for evaluation purposes.
    
    Returns:
        List of Item objects representing the evaluation catalog
    """
    return [
        # Textbooks
        Item(
            id="eval_001",
            title="Calculus Early Transcendentals",
            description="James Stewart calculus textbook. Covers limits, derivatives, integrals, and series. Good condition with minimal highlighting.",
            category="Textbooks",
            course="BSIT",
            year="1st year",
            condition="Good",
            owner_name="Student A",
            owner_id="eval_u1",
            type=ListingType.SELL,
            price=450.0,
            worth=1200.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_002",
            title="Engineering Mathematics",
            description="K.A. Stroud engineering math textbook. Covers algebra, calculus, differential equations, and complex numbers. Essential for engineering students.",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Like new",
            owner_name="Student B",
            owner_id="eval_u2",
            type=ListingType.SELL,
            price=500.0,
            worth=1100.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_003",
            title="Data Structures and Algorithms in Python",
            description="Michael T. Goodrich textbook. Covers linked lists, trees, graphs, sorting, and searching algorithms with Python implementations.",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="New",
            owner_name="Student C",
            owner_id="eval_u3",
            type=ListingType.SWAP,
            price=0.0,
            worth=950.0,
            swap_for="Operating Systems textbook",
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_004",
            title="Physics for Scientists and Engineers",
            description="Serway and Jewett physics textbook. Covers mechanics, thermodynamics, waves, optics, and modern physics.",
            category="Textbooks",
            course="BSIT",
            year="2nd year",
            condition="Fair",
            owner_name="Student D",
            owner_id="eval_u4",
            type=ListingType.SELL,
            price=350.0,
            worth=1000.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_005",
            title="Chemistry: The Central Science",
            description="Brown, LeMay, and Bursten chemistry textbook. General chemistry covering atomic structure, bonding, reactions, and organic chemistry.",
            category="Textbooks",
            course="BSIT",
            year="1st year",
            condition="Good",
            owner_name="Student E",
            owner_id="eval_u5",
            type=ListingType.SELL,
            price=400.0,
            worth=950.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_006",
            title="Operating System Concepts",
            description="Silberschatz, Galvin, and Gagne OS textbook. Covers processes, memory management, file systems, and security.",
            category="Textbooks",
            course="BSCS",
            year="3rd year",
            condition="Like new",
            owner_name="Student F",
            owner_id="eval_u6",
            type=ListingType.SELL,
            price=550.0,
            worth=1300.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_007",
            title="Database System Concepts",
            description="Silberschatz database textbook. Covers relational model, SQL, normalization, transactions, and distributed databases.",
            category="Textbooks",
            course="BSCS",
            year="3rd year",
            condition="Good",
            owner_name="Student G",
            owner_id="eval_u7",
            type=ListingType.SWAP,
            price=0.0,
            worth=1100.0,
            swap_for="Data Structures textbook",
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_008",
            title="Discrete Mathematics",
            description="Rosen discrete math textbook. Covers logic, sets, functions, relations, graphs, and combinatorics.",
            category="Textbooks",
            course="BSCS",
            year="1st year",
            condition="New",
            owner_name="Student H",
            owner_id="eval_u8",
            type=ListingType.SELL,
            price=480.0,
            worth=1050.0,
            status=ItemStatus.ACTIVE,
        ),
        
        # Drafting Tools
        Item(
            id="eval_009",
            title="Complete Engineering Drafting Set",
            description="T-square, triangles, compass, scale, and protractor set. Used for one semester. All tools in working condition.",
            category="Drafting tools",
            course="BSCS",
            year="1st year",
            condition="Like new",
            owner_name="Student I",
            owner_id="eval_u9",
            type=ListingType.SELL,
            price=300.0,
            worth=800.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_010",
            title="Technical Drawing Instruments",
            description="Drafting board with T-square, French curves, and drafting pencils. Good for engineering drawing classes.",
            category="Drafting tools",
            course="BSIT",
            year="1st year",
            condition="Good",
            owner_name="Student J",
            owner_id="eval_u10",
            type=ListingType.FREE,
            price=0.0,
            worth=600.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_011",
            title="Architectural Scale and Compass",
            description="Architect's scale ruler and compass set. Used for architectural drafting courses.",
            category="Drafting tools",
            course="BSCS",
            year="2nd year",
            condition="Fair",
            owner_name="Student K",
            owner_id="eval_u11",
            type=ListingType.SWAP,
            price=0.0,
            worth=350.0,
            swap_for="Engineering calculator",
            status=ItemStatus.ACTIVE,
        ),
        
        # Calculators
        Item(
            id="eval_012",
            title="Casio fx-991EX Scientific Calculator",
            description="ClassWiz scientific calculator with 552 functions. Includes natural textbook display. Perfect for engineering and science courses.",
            category="Calculators",
            course="BSIT",
            year="3rd year",
            condition="Like new",
            owner_name="Student L",
            owner_id="eval_u12",
            type=ListingType.SELL,
            price=650.0,
            worth=1400.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_013",
            title="Casio fx-570ES Plus Calculator",
            description="Scientific calculator with 417 functions. Good condition with minor scratches on screen.",
            category="Calculators",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Student M",
            owner_id="eval_u13",
            type=ListingType.SELL,
            price=400.0,
            worth=900.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_014",
            title="Sharp EL-531X Scientific Calculator",
            description="Scientific calculator with 273 functions. Battery operated. Works perfectly.",
            category="Calculators",
            course="BSIT",
            year="1st year",
            condition="Like new",
            owner_name="Student N",
            owner_id="eval_u14",
            type=ListingType.FREE,
            price=0.0,
            worth=600.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_015",
            title="Texas Instruments TI-84 Plus",
            description="Graphing calculator for advanced mathematics. Includes USB cable and manual. Good for calculus and statistics.",
            category="Calculators",
            course="BSCS",
            year="3rd year",
            condition="Fair",
            owner_name="Student O",
            owner_id="eval_u15",
            type=ListingType.SWAP,
            price=0.0,
            worth=3500.0,
            swap_for="Laptop or tablet",
            status=ItemStatus.ACTIVE,
        ),
        
        # Lab Gowns
        Item(
            id="eval_016",
            title="Laboratory Gown Size M",
            description="White lab gown for chemistry and physics labs. Washed and ironed. Name tag area is clean.",
            category="Lab gowns",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Student P",
            owner_id="eval_u16",
            type=ListingType.SWAP,
            price=0.0,
            worth=450.0,
            swap_for="Lab gown size L",
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_017",
            title="Lab Coat Size L",
            description="Laboratory gown for science courses. Brand new, never used. Still has tags.",
            category="Lab gowns",
            course="BSIT",
            year="1st year",
            condition="New",
            owner_name="Student Q",
            owner_id="eval_u17",
            type=ListingType.SELL,
            price=350.0,
            worth=500.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_018",
            title="Science Lab Gown Size S",
            description="Small size lab gown. Used for one semester only. Clean and ready to use.",
            category="Lab gowns",
            course="BSCS",
            year="1st year",
            condition="Like new",
            owner_name="Student R",
            owner_id="eval_u18",
            type=ListingType.FREE,
            price=0.0,
            worth=400.0,
            status=ItemStatus.ACTIVE,
        ),
        
        # Uniforms
        Item(
            id="eval_019",
            title="PE Uniform Set Size L",
            description="Physical Education uniform with shirt and jogging pants. Size L. Used for one semester.",
            category="Uniforms",
            course="BSIT",
            year="1st year",
            condition="Good",
            owner_name="Student S",
            owner_id="eval_u19",
            type=ListingType.SELL,
            price=200.0,
            worth=550.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_020",
            title="College Uniform Size M",
            description="Official college uniform with blouse and skirt. Size M. Good condition with minor wear.",
            category="Uniforms",
            course="BSCS",
            year="2nd year",
            condition="Fair",
            owner_name="Student T",
            owner_id="eval_u20",
            type=ListingType.SWAP,
            price=0.0,
            worth=800.0,
            swap_for="Uniform size L",
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_021",
            title="PE Uniform Size XL",
            description="Large PE uniform set. Brand new, never worn. Tags still attached.",
            category="Uniforms",
            course="BSIT",
            year="2nd year",
            condition="New",
            owner_name="Student U",
            owner_id="eval_u21",
            type=ListingType.SELL,
            price=350.0,
            worth=600.0,
            status=ItemStatus.ACTIVE,
        ),
        
        # General School Supplies
        Item(
            id="eval_022",
            title="Engineering Notebook Set",
            description="Set of 5 engineering notebooks with grid paper. Good for calculations and diagrams.",
            category="School supplies",
            course="BSCS",
            year="2nd year",
            condition="New",
            owner_name="Student V",
            owner_id="eval_u22",
            type=ListingType.FREE,
            price=0.0,
            worth=300.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_023",
            title="Ballpoint Pens Pack",
            description="Pack of 12 blue ballpoint pens. Brand new in packaging.",
            category="School supplies",
            course="BSIT",
            year="1st year",
            condition="New",
            owner_name="Student W",
            owner_id="eval_u23",
            type=ListingType.FREE,
            price=0.0,
            worth=150.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_024",
            title="Scientific Graphing Paper Pad",
            description="Pad of 100 sheets of graphing paper. 5mm grid. Good for engineering and math courses.",
            category="School supplies",
            course="BSCS",
            year="1st year",
            condition="Like new",
            owner_name="Student X",
            owner_id="eval_u24",
            type=ListingType.SELL,
            price=50.0,
            worth=100.0,
            status=ItemStatus.ACTIVE,
        ),
        
        # Additional Textbooks for variety
        Item(
            id="eval_025",
            title="Linear Algebra and Its Applications",
            description="David C. Lay linear algebra textbook. Covers vectors, matrices, transformations, and eigenvalues.",
            category="Textbooks",
            course="BSCS",
            year="2nd year",
            condition="Good",
            owner_name="Student Y",
            owner_id="eval_u25",
            type=ListingType.SELL,
            price=420.0,
            worth=1000.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_026",
            title="Probability and Statistics",
            description="DeGroot and Schervish statistics textbook. Covers probability distributions, estimation, hypothesis testing, and regression.",
            category="Textbooks",
            course="BSIT",
            year="3rd year",
            condition="Like new",
            owner_name="Student Z",
            owner_id="eval_u26",
            type=ListingType.SWAP,
            price=0.0,
            worth=1150.0,
            swap_for="Calculus textbook",
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_027",
            title="Computer Networks",
            description="Tanenbaum computer networks textbook. Covers OSI model, TCP/IP, routing, and network security.",
            category="Textbooks",
            course="BSCS",
            year="3rd year",
            condition="Fair",
            owner_name="Student AA",
            owner_id="eval_u27",
            type=ListingType.SELL,
            price=380.0,
            worth=950.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_028",
            title="Software Engineering",
            description="Pressman software engineering textbook. Covers software lifecycle, requirements, design, testing, and maintenance.",
            category="Textbooks",
            course="BSCS",
            year="4th year",
            condition="Good",
            owner_name="Student AB",
            owner_id="eval_u28",
            type=ListingType.SELL,
            price=520.0,
            worth=1200.0,
            status=ItemStatus.ACTIVE,
        ),
        
        # Additional Drafting Tools
        Item(
            id="eval_029",
            title="Drafting Table Lamp",
            description="LED drafting table lamp with adjustable brightness. Good for late-night drafting work.",
            category="Drafting tools",
            course="BSCS",
            year="2nd year",
            condition="Like new",
            owner_name="Student AC",
            owner_id="eval_u29",
            type=ListingType.SELL,
            price=250.0,
            worth=500.0,
            status=ItemStatus.ACTIVE,
        ),
        Item(
            id="eval_030",
            title="Engineering Drawing Template Set",
            description="Set of plastic templates for circles, ellipses, and architectural symbols. Useful for technical drawing.",
            category="Drafting tools",
            course="BSIT",
            year="1st year",
            condition="Good",
            owner_name="Student AD",
            owner_id="eval_u30",
            type=ListingType.FREE,
            price=0.0,
            worth=200.0,
            status=ItemStatus.ACTIVE,
        ),
    ]


def get_manual_relevance_judgments() -> Dict[str, Dict[str, int]]:
    """
    Get manually reviewed relevance judgments for evaluation queries.
    
    Each query maps to a dictionary of item IDs and their relevance scores.
    Relevance scale: 0 = Not relevant, 1 = Partially relevant, 2 = Highly relevant
    
    These judgments were created by the project team for evaluation purposes.
    They are NOT derived from actual user behavior.
    
    Returns:
        Dictionary mapping query strings to relevance label dictionaries
    """
    return {
        "calculus textbook": {
            # Highly relevant (2): Directly matches calculus textbooks
            "eval_001": 2,  # Calculus Early Transcendentals - exact match
            "eval_015": 1,  # TI-84 Plus - useful for calculus (partially relevant)
            
            # Partially relevant (1): Math-related but not specifically calculus
            "eval_002": 1,  # Engineering Mathematics - contains calculus content
            "eval_004": 1,  # Physics for Scientists - uses calculus
            "eval_008": 1,  # Discrete Mathematics - math textbook but different topic
            "eval_025": 1,  # Linear Algebra - math textbook but different topic
            "eval_026": 1,  # Probability and Statistics - math textbook but different topic
            
            # Not relevant (0): Other categories
            "eval_003": 0,  # Data Structures - CS topic, not calculus
            "eval_005": 0,  # Chemistry - science but not calculus
            "eval_006": 0,  # Operating Systems - CS topic
            "eval_007": 0,  # Database Systems - CS topic
            "eval_009": 0,  # Drafting tools
            "eval_010": 0,  # Drafting tools
            "eval_011": 0,  # Drafting tools
            "eval_012": 0,  # Calculator - tool, not textbook
            "eval_013": 0,  # Calculator - tool, not textbook
            "eval_014": 0,  # Calculator - tool, not textbook
            "eval_016": 0,  # Lab gown
            "eval_017": 0,  # Lab gown
            "eval_018": 0,  # Lab gown
            "eval_019": 0,  # Uniform
            "eval_020": 0,  # Uniform
            "eval_021": 0,  # Uniform
            "eval_022": 0,  # School supplies
            "eval_023": 0,  # School supplies
            "eval_024": 0,  # School supplies
            "eval_027": 0,  # Computer Networks
            "eval_028": 0,  # Software Engineering
            "eval_029": 0,  # Drafting lamp
            "eval_030": 0,  # Drafting templates
        },
        
        "scientific calculator": {
            # Highly relevant (2): Scientific calculators
            "eval_012": 2,  # Casio fx-991EX - exact match
            "eval_013": 2,  # Casio fx-570ES - exact match
            "eval_014": 2,  # Sharp EL-531X - exact match
            
            # Partially relevant (1): Graphing calculator (more advanced)
            "eval_015": 1,  # TI-84 Plus - graphing calculator, more advanced than needed
            
            # Not relevant (0): Other categories
            "eval_001": 0,  # Calculus textbook
            "eval_002": 0,  # Engineering math
            "eval_003": 0,  # Data Structures
            "eval_004": 0,  # Physics
            "eval_005": 0,  # Chemistry
            "eval_006": 0,  # OS
            "eval_007": 0,  # Database
            "eval_008": 0,  # Discrete math
            "eval_009": 0,  # Drafting tools
            "eval_010": 0,  # Drafting tools
            "eval_011": 0,  # Drafting tools
            "eval_016": 0,  # Lab gown
            "eval_017": 0,  # Lab gown
            "eval_018": 0,  # Lab gown
            "eval_019": 0,  # Uniform
            "eval_020": 0,  # Uniform
            "eval_021": 0,  # Uniform
            "eval_022": 0,  # School supplies
            "eval_023": 0,  # School supplies
            "eval_024": 0,  # School supplies
            "eval_025": 0,  # Linear algebra
            "eval_026": 0,  # Statistics
            "eval_027": 0,  # Computer networks
            "eval_028": 0,  # Software engineering
            "eval_029": 0,  # Drafting lamp
            "eval_030": 0,  # Drafting templates
        },
        
        "drafting tools engineering drawing": {
            # Highly relevant (2): Drafting tools for engineering
            "eval_009": 2,  # Complete Engineering Drafting Set - exact match
            "eval_010": 2,  # Technical Drawing Instruments - exact match
            "eval_011": 2,  # Architectural Scale and Compass - exact match
            "eval_029": 1,  # Drafting Table Lamp - accessory for drafting (partially relevant)
            "eval_030": 2,  # Engineering Drawing Template Set - exact match
            
            # Partially relevant (1): Related but not drafting tools
            "eval_024": 1,  # Graphing Paper - used with drafting tools
            
            # Not relevant (0): Other categories
            "eval_001": 0,  # Calculus textbook
            "eval_002": 0,  # Engineering math - textbook, not tool
            "eval_003": 0,  # Data Structures
            "eval_004": 0,  # Physics
            "eval_005": 0,  # Chemistry
            "eval_006": 0,  # OS
            "eval_007": 0,  # Database
            "eval_008": 0,  # Discrete math
            "eval_012": 0,  # Calculator
            "eval_013": 0,  # Calculator
            "eval_014": 0,  # Calculator
            "eval_015": 0,  # Graphing calculator
            "eval_016": 0,  # Lab gown
            "eval_017": 0,  # Lab gown
            "eval_018": 0,  # Lab gown
            "eval_019": 0,  # Uniform
            "eval_020": 0,  # Uniform
            "eval_021": 0,  # Uniform
            "eval_022": 0,  # School supplies
            "eval_023": 0,  # School supplies
            "eval_025": 0,  # Linear algebra
            "eval_026": 0,  # Statistics
            "eval_027": 0,  # Computer networks
            "eval_028": 0,  # Software engineering
        },
        
        "laboratory gown lab coat": {
            # Highly relevant (2): Lab gowns
            "eval_016": 2,  # Laboratory Gown Size M - exact match
            "eval_017": 2,  # Lab Coat Size L - exact match
            "eval_018": 2,  # Science Lab Gown Size S - exact match
            
            # Not relevant (0): Other categories
            "eval_001": 0,  # Calculus
            "eval_002": 0,  # Engineering math
            "eval_003": 0,  # Data Structures
            "eval_004": 0,  # Physics
            "eval_005": 0,  # Chemistry
            "eval_006": 0,  # OS
            "eval_007": 0,  # Database
            "eval_008": 0,  # Discrete math
            "eval_009": 0,  # Drafting tools
            "eval_010": 0,  # Drafting tools
            "eval_011": 0,  # Drafting tools
            "eval_012": 0,  # Calculator
            "eval_013": 0,  # Calculator
            "eval_014": 0,  # Calculator
            "eval_015": 0,  # Graphing calculator
            "eval_019": 0,  # Uniform
            "eval_020": 0,  # Uniform
            "eval_021": 0,  # Uniform
            "eval_022": 0,  # School supplies
            "eval_023": 0,  # School supplies
            "eval_024": 0,  # School supplies
            "eval_025": 0,  # Linear algebra
            "eval_026": 0,  # Statistics
            "eval_027": 0,  # Computer networks
            "eval_028": 0,  # Software engineering
            "eval_029": 0,  # Drafting lamp
            "eval_030": 0,  # Drafting templates
        },
        
        "PE uniform physical education": {
            # Highly relevant (2): PE uniforms
            "eval_019": 2,  # PE Uniform Set Size L - exact match
            "eval_021": 2,  # PE Uniform Size XL - exact match
            
            # Partially relevant (1): College uniform (similar category but different type)
            "eval_020": 1,  # College Uniform - uniform but not PE specific
            
            # Not relevant (0): Other categories
            "eval_001": 0,  # Calculus
            "eval_002": 0,  # Engineering math
            "eval_003": 0,  # Data Structures
            "eval_004": 0,  # Physics
            "eval_005": 0,  # Chemistry
            "eval_006": 0,  # OS
            "eval_007": 0,  # Database
            "eval_008": 0,  # Discrete math
            "eval_009": 0,  # Drafting tools
            "eval_010": 0,  # Drafting tools
            "eval_011": 0,  # Drafting tools
            "eval_012": 0,  # Calculator
            "eval_013": 0,  # Calculator
            "eval_014": 0,  # Calculator
            "eval_015": 0,  # Graphing calculator
            "eval_016": 0,  # Lab gown
            "eval_017": 0,  # Lab gown
            "eval_018": 0,  # Lab gown
            "eval_022": 0,  # School supplies
            "eval_023": 0,  # School supplies
            "eval_024": 0,  # School supplies
            "eval_025": 0,  # Linear algebra
            "eval_026": 0,  # Statistics
            "eval_027": 0,  # Computer networks
            "eval_028": 0,  # Software engineering
            "eval_029": 0,  # Drafting lamp
            "eval_030": 0,  # Drafting templates
        },
        
        "computer science programming textbook": {
            # Highly relevant (2): CS programming textbooks
            "eval_003": 2,  # Data Structures and Algorithms - exact match
            "eval_006": 2,  # Operating System Concepts - CS textbook
            "eval_007": 2,  # Database System Concepts - CS textbook
            "eval_027": 2,  # Computer Networks - CS textbook
            "eval_028": 2,  # Software Engineering - CS textbook
            
            # Partially relevant (1): Math textbooks used in CS
            "eval_008": 1,  # Discrete Mathematics - foundational for CS
            "eval_025": 1,  # Linear Algebra - used in CS algorithms
            "eval_026": 1,  # Probability and Statistics - used in ML/AI
            
            # Not relevant (0): Other categories
            "eval_001": 0,  # Calculus - math but not CS-specific
            "eval_002": 0,  # Engineering math - general engineering
            "eval_004": 0,  # Physics - science
            "eval_005": 0,  # Chemistry - science
            "eval_009": 0,  # Drafting tools
            "eval_010": 0,  # Drafting tools
            "eval_011": 0,  # Drafting tools
            "eval_012": 0,  # Calculator
            "eval_013": 0,  # Calculator
            "eval_014": 0,  # Calculator
            "eval_015": 0,  # Graphing calculator
            "eval_016": 0,  # Lab gown
            "eval_017": 0,  # Lab gown
            "eval_018": 0,  # Lab gown
            "eval_019": 0,  # Uniform
            "eval_020": 0,  # Uniform
            "eval_021": 0,  # Uniform
            "eval_022": 0,  # School supplies
            "eval_023": 0,  # School supplies
            "eval_024": 0,  # School supplies
            "eval_029": 0,  # Drafting lamp
            "eval_030": 0,  # Drafting templates
        },
        
        "school supplies notebooks pens": {
            # Highly relevant (2): School supplies
            "eval_022": 2,  # Engineering Notebook Set - exact match
            "eval_023": 2,  # Ballpoint Pens Pack - exact match
            "eval_024": 2,  # Scientific Graphing Paper Pad - exact match
            
            # Partially relevant (1): Textbooks (related to school but not supplies)
            "eval_001": 1,  # Calculus - school-related
            "eval_002": 1,  # Engineering math - school-related
            "eval_003": 1,  # Data Structures - school-related
            
            # Not relevant (0): Other categories
            "eval_004": 0,  # Physics
            "eval_005": 0,  # Chemistry
            "eval_006": 0,  # OS
            "eval_007": 0,  # Database
            "eval_008": 0,  # Discrete math
            "eval_009": 0,  # Drafting tools
            "eval_010": 0,  # Drafting tools
            "eval_011": 0,  # Drafting tools
            "eval_012": 0,  # Calculator
            "eval_013": 0,  # Calculator
            "eval_014": 0,  # Calculator
            "eval_015": 0,  # Graphing calculator
            "eval_016": 0,  # Lab gown
            "eval_017": 0,  # Lab gown
            "eval_018": 0,  # Lab gown
            "eval_019": 0,  # Uniform
            "eval_020": 0,  # Uniform
            "eval_021": 0,  # Uniform
            "eval_025": 0,  # Linear algebra
            "eval_026": 0,  # Statistics
            "eval_027": 0,  # Computer networks
            "eval_028": 0,  # Software engineering
            "eval_029": 0,  # Drafting lamp
            "eval_030": 0,  # Drafting templates
        },
    }


def get_relevance_judgment_reasons() -> Dict[str, Dict[str, str]]:
    """
    Get reasons for each relevance judgment.
    
    Returns:
        Dictionary mapping query-item pairs to judgment reasons
    """
    return {
        "calculus textbook": {
            "eval_001": "Direct match: Title explicitly mentions 'Calculus'",
            "eval_002": "Partial: Engineering mathematics contains calculus content",
            "eval_003": "Not relevant: Computer science topic, not calculus",
            "eval_004": "Partial: Physics uses calculus but is not a calculus textbook",
            "eval_005": "Not relevant: Chemistry, not calculus",
            "eval_006": "Not relevant: Operating systems, not calculus",
            "eval_007": "Not relevant: Database systems, not calculus",
            "eval_008": "Partial: Mathematics textbook but different topic (discrete math)",
            "eval_015": "Partial: Graphing calculator useful for calculus but not a textbook",
            "eval_025": "Partial: Mathematics textbook but different topic (linear algebra)",
            "eval_026": "Partial: Mathematics textbook but different topic (statistics)",
        },
        "scientific calculator": {
            "eval_012": "Direct match: Scientific calculator",
            "eval_013": "Direct match: Scientific calculator",
            "eval_014": "Direct match: Scientific calculator",
            "eval_015": "Partial: Graphing calculator (more advanced than needed)",
        },
        "drafting tools engineering drawing": {
            "eval_009": "Direct match: Complete engineering drafting set",
            "eval_010": "Direct match: Technical drawing instruments",
            "eval_011": "Direct match: Architectural scale and compass",
            "eval_024": "Partial: Graphing paper used with drafting tools",
            "eval_029": "Partial: Drafting table lamp (accessory)",
            "eval_030": "Direct match: Engineering drawing template set",
        },
        "laboratory gown lab coat": {
            "eval_016": "Direct match: Laboratory gown",
            "eval_017": "Direct match: Lab coat",
            "eval_018": "Direct match: Science lab gown",
        },
        "PE uniform physical education": {
            "eval_019": "Direct match: PE uniform",
            "eval_020": "Partial: College uniform (similar category but not PE)",
            "eval_021": "Direct match: PE uniform",
        },
        "computer science programming textbook": {
            "eval_003": "Direct match: Data structures and algorithms textbook",
            "eval_006": "Direct match: Operating systems textbook",
            "eval_007": "Direct match: Database systems textbook",
            "eval_008": "Partial: Discrete mathematics (foundational for CS)",
            "eval_025": "Partial: Linear algebra (used in CS algorithms)",
            "eval_026": "Partial: Probability and statistics (used in ML/AI)",
            "eval_027": "Direct match: Computer networks textbook",
            "eval_028": "Direct match: Software engineering textbook",
        },
        "school supplies notebooks pens": {
            "eval_001": "Partial: School-related but textbook, not supply",
            "eval_002": "Partial: School-related but textbook, not supply",
            "eval_003": "Partial: School-related but textbook, not supply",
            "eval_022": "Direct match: Engineering notebook set",
            "eval_023": "Direct match: Ballpoint pens pack",
            "eval_024": "Direct match: Graphing paper pad",
        },
    }
