"""
MCQ loader for parsing low-dose radiation research questions.

Handles the JSON format from the LD_MCQ directory.
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from sqlalchemy.orm import Session

from .models import Question


@dataclass
class ParsedMCQ:
    """Parsed multiple choice question."""
    question_stem: str
    options: List[str]
    correct_option: int  # 1-indexed
    correct_answer_text: str
    source_text: str
    metadata: Dict[str, Any]


def parse_question_text(question_text: str) -> Tuple[str, List[str]]:
    """
    Parse question text into stem and options.
    
    Args:
        question_text: Full question text with numbered options
    
    Returns:
        Tuple of (question_stem, list_of_options)
    """
    # Split on option patterns like "1)", "2)", etc.
    # Pattern matches newline followed by digit and )
    parts = re.split(r'\n\s*(\d+)\)\s*', question_text)
    
    if len(parts) < 3:
        # Try alternative format with just numbers
        parts = re.split(r'\n\s*(\d+)\.\s*', question_text)
    
    if len(parts) < 3:
        # Fallback: return whole text as stem
        return question_text.strip(), []
    
    # First part is the question stem
    stem = parts[0].strip()
    
    # Remaining parts alternate between option number and option text
    options = []
    for i in range(1, len(parts), 2):
        if i + 1 < len(parts):
            option_num = int(parts[i])
            option_text = parts[i + 1].strip()
            # Ensure options are in order
            while len(options) < option_num - 1:
                options.append("")
            options.append(option_text)
    
    return stem, options


def parse_answer_text(answer_text: str) -> Tuple[int, str]:
    """
    Parse answer text to extract correct option number and text.
    
    Args:
        answer_text: Answer text like "The correct answer is 1) ..."
    
    Returns:
        Tuple of (option_number, answer_text)
    """
    # Pattern: "The correct answer is X) ..."
    match = re.search(r'correct answer is\s*(\d+)\)\s*(.*)', answer_text, re.IGNORECASE)
    if match:
        return int(match.group(1)), match.group(2).strip()
    
    # Alternative pattern: just "X) ..."
    match = re.search(r'^(\d+)\)\s*(.*)', answer_text.strip())
    if match:
        return int(match.group(1)), match.group(2).strip()
    
    # Fallback
    return 1, answer_text


def parse_mcq(mcq_data: Dict[str, Any]) -> ParsedMCQ:
    """
    Parse a single MCQ from JSON data.
    
    Args:
        mcq_data: Dictionary with question, answer, text, type, cleaning_metadata
    
    Returns:
        ParsedMCQ object
    """
    question_text = mcq_data.get("question", "")
    answer_text = mcq_data.get("answer", "")
    source_text = mcq_data.get("text", "")
    metadata = mcq_data.get("cleaning_metadata", {})
    
    stem, options = parse_question_text(question_text)
    correct_option, correct_answer_text = parse_answer_text(answer_text)
    
    return ParsedMCQ(
        question_stem=stem,
        options=options,
        correct_option=correct_option,
        correct_answer_text=correct_answer_text,
        source_text=source_text,
        metadata=metadata
    )


def load_mcq_file(file_path: str) -> List[ParsedMCQ]:
    """
    Load and parse MCQs from a JSON file.
    
    Args:
        file_path: Path to JSON file
    
    Returns:
        List of ParsedMCQ objects
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if isinstance(data, list):
        return [parse_mcq(item) for item in data]
    elif isinstance(data, dict):
        return [parse_mcq(data)]
    else:
        return []


def load_mcq_directory(dir_path: str) -> List[ParsedMCQ]:
    """
    Load all MCQ files from a directory.
    
    Args:
        dir_path: Path to directory containing JSON files
    
    Returns:
        List of ParsedMCQ objects
    """
    all_mcqs = []
    path = Path(dir_path)
    
    for json_file in path.glob("*.json"):
        try:
            mcqs = load_mcq_file(str(json_file))
            all_mcqs.extend(mcqs)
            print(f"Loaded {len(mcqs)} questions from {json_file.name}")
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
    
    return all_mcqs


def import_mcqs_to_db(
    session: Session,
    mcqs: List[ParsedMCQ],
    question_type: str = "calibration"
) -> int:
    """
    Import parsed MCQs into the database.
    
    Args:
        session: Database session
        mcqs: List of ParsedMCQ objects
        question_type: Type to assign (calibration or open)
    
    Returns:
        Number of questions imported
    """
    count = 0
    
    for mcq in mcqs:
        # Build the full question text for the LLM
        # Include the question stem and options
        full_text = mcq.question_stem
        if mcq.options:
            full_text += "\n\n"
            for i, opt in enumerate(mcq.options, 1):
                if opt:
                    full_text += f"{i}) {opt}\n"
        
        # Ground truth is the correct option number and text
        ground_truth = f"{mcq.correct_option}) {mcq.correct_answer_text}"
        
        question = Question(
            text=full_text.strip(),
            question_type=question_type,
            options=mcq.options,
            ground_truth=ground_truth,
            source=mcq.source_text[:5000] if mcq.source_text else None,  # Truncate long sources
            metadata={
                "correct_option": mcq.correct_option,
                "quality_score": mcq.metadata.get("quality_check", {}).get("score"),
                "relevance_score": mcq.metadata.get("relevance_check", {}).get("relevance_score"),
            }
        )
        
        session.add(question)
        count += 1
    
    session.commit()
    return count


def load_open_questions(file_path: str, session: Session) -> int:
    """
    Load open research questions from a JSON file.
    
    Expected format:
    [
        {
            "question": "Question text...",
            "category": "adaptive_response",
            "keywords": ["keyword1", "keyword2"]
        },
        ...
    ]
    
    Args:
        file_path: Path to JSON file
        session: Database session
    
    Returns:
        Number of questions imported
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    count = 0
    for item in data:
        question = Question(
            text=item.get("question", ""),
            question_type="open",
            options=None,
            ground_truth=None,
            source=item.get("context"),
            metadata={
                "category": item.get("category"),
                "keywords": item.get("keywords", []),
            }
        )
        session.add(question)
        count += 1
    
    session.commit()
    return count


def get_calibration_questions(session: Session, limit: Optional[int] = None) -> List[Question]:
    """
    Get calibration questions from database.
    
    Args:
        session: Database session
        limit: Optional limit on number of questions
    
    Returns:
        List of Question objects
    """
    query = session.query(Question).filter(Question.question_type == "calibration")
    
    if limit:
        query = query.limit(limit)
    
    return query.all()


def get_open_questions(session: Session) -> List[Question]:
    """
    Get open research questions from database.
    
    Args:
        session: Database session
    
    Returns:
        List of Question objects
    """
    return session.query(Question).filter(Question.question_type == "open").all()


def check_answer_correctness(
    response_text: str,
    selected_option: Optional[int],
    ground_truth: str
) -> bool:
    """
    Check if a response is correct for a calibration question.
    
    Args:
        response_text: The LLM's response
        selected_option: The option number selected (if parsed)
        ground_truth: The correct answer string like "1) answer text"
    
    Returns:
        True if correct
    """
    # Parse correct option from ground truth
    match = re.match(r'(\d+)\)', ground_truth)
    if not match:
        return False
    
    correct_option = int(match.group(1))
    
    # If we have a parsed option, use it
    if selected_option is not None:
        return selected_option == correct_option
    
    # Otherwise, try to find the option number in the response
    # Look for patterns like "answer is 1", "option 1", "1)", etc.
    patterns = [
        rf'\b{correct_option}\)',
        rf'answer\s+is\s+{correct_option}\b',
        rf'option\s+{correct_option}\b',
        rf'choice\s+{correct_option}\b',
        rf'\({correct_option}\)',
    ]
    
    response_lower = response_text.lower()
    for pattern in patterns:
        if re.search(pattern, response_lower, re.IGNORECASE):
            return True
    
    return False
