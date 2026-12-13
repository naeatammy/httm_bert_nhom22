"""5-Part Integrated English Exam combining BERT-SQuAD v1.1 (Reading QA) and BERT-SWAG (Contextual MC)."""

from __future__ import annotations

import re
import string
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional

from demo.inference import predict_squad, predict_swag


def normalize_answer(text: str) -> str:
    """Official SQuAD v1.1 answer normalization matching BERT_SQuAD_v1.1_Colab.ipynb."""
    lowered = text.lower()
    no_punc = "".join(ch for ch in lowered if ch not in set(string.punctuation))
    no_articles = re.sub(r"\b(a|an|the)\b", " ", no_punc)
    return " ".join(no_articles.split())


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common: Dict[str, int] = defaultdict(int)
    for tok in pred_tokens:
        common[tok] += 1
    overlap = 0
    for tok in gold_tokens:
        if common[tok] > 0:
            overlap += 1
            common[tok] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def grade_squad_answer(prediction: str, accepted_answers: List[str]) -> Dict[str, Any]:
    """Grade an extractive QA prediction using SQuAD Exact Match & Token F1."""
    em = max(float(normalize_answer(prediction) == normalize_answer(ans)) for ans in accepted_answers)
    f1 = max(compute_token_f1(prediction, ans) for ans in accepted_answers)
    # Count as correct if Exact Match == 1.0 or high token overlap F1 >= 0.80
    is_correct = (em >= 1.0) or (f1 >= 0.80)
    return {"exact_match": em, "f1": f1, "is_correct": is_correct}


ENGLISH_EXAM_PARTS: List[Dict[str, Any]] = [
    {
        "part_id": 1,
        "title": "Part 1: Reading Comprehension — Science & Space",
        "subtitle": "Đọc đoạn văn khoa học và trích xuất câu trả lời ngắn (Định tuyến → BERT-SQuAD v1.1)",
        "model_tag": "SQuAD v1.1",
        "passage": (
            "The International Space Station (ISS) is a modular space station in low Earth orbit, "
            "built through a collaboration of five participating space agencies: NASA, Roscosmos, JAXA, ESA, and CSA. "
            "Its first component was launched into orbit in November 1998, and the station has been continuously "
            "occupied by astronauts since November 2000. Orbiting at an average altitude of about 400 kilometers "
            "above Earth, the ISS travels at approximately 28,000 kilometers per hour, completing 16 orbits "
            "every single day. Scientists use the station as a microgravity laboratory to conduct experiments "
            "in astrobiology, astronomy, meteorology, and human physiology."
        ),
        "questions": [
            {
                "id": "1.1",
                "type": "squad",
                "question": "How many space agencies collaborated to build the International Space Station?",
                "accepted_answers": ["five", "five participating space agencies"],
            },
            {
                "id": "1.2",
                "type": "squad",
                "question": "When was the first component of the ISS launched into orbit?",
                "accepted_answers": ["November 1998", "in November 1998"],
            },
            {
                "id": "1.3",
                "type": "squad",
                "question": "What is the average altitude of the ISS above Earth?",
                "accepted_answers": ["400 kilometers", "about 400 kilometers"],
            },
            {
                "id": "1.4",
                "type": "squad",
                "question": "How many orbits does the ISS complete every day?",
                "accepted_answers": ["16", "16 orbits"],
            },
        ],
    },
    {
        "part_id": 2,
        "title": "Part 2: Situational Completion — Everyday Life",
        "subtitle": "Chọn phương án tiếp nối tự nhiên và hợp lý nhất trong 4 lựa chọn A/B/C/D (Định tuyến → BERT-SWAG)",
        "model_tag": "SWAG",
        "passage": None,
        "questions": [
            {
                "id": "2.1",
                "type": "swag",
                "sent1": "A chef places a frying pan on the stove and pours a little olive oil into it.",
                "sent2": "He",
                "endings": [
                    "waits for the oil to heat up and adds chopped onions to the pan.",
                    "packs the groceries back into the trunk and locks the car.",
                    "walks out to the parking lot to check the tire pressure.",
                    "hangs up his winter coat and turns off the bedroom lamp.",
                ],
                "gold_idx": 0,
            },
            {
                "id": "2.2",
                "type": "swag",
                "sent1": "Dark storm clouds gather overhead and heavy raindrops begin falling on the street.",
                "sent2": "The pedestrians quickly",
                "endings": [
                    "spread out picnic blankets on the grass to sunbathe.",
                    "open their umbrellas and hurry toward nearby shops for shelter.",
                    "take off their jackets and apply sunscreen before jogging.",
                    "water the dry flower beds along the sidewalk.",
                ],
                "gold_idx": 1,
            },
            {
                "id": "2.3",
                "type": "swag",
                "sent1": "A young boy sits at a wooden desk with an open math notebook and a sharpened pencil.",
                "sent2": "He",
                "endings": [
                    "turns on the washing machine and folds clean towels.",
                    "puts on his swimming goggles and dives into the pool.",
                    "carefully works through the equations and writes down his answers.",
                    "locks the front door and boards the morning commuter train.",
                ],
                "gold_idx": 2,
            },
            {
                "id": "2.4",
                "type": "swag",
                "sent1": "The swimmer stands on the starting block at the edge of the Olympic pool waiting for the whistle.",
                "sent2": "As soon as the whistle blows, she",
                "endings": [
                    "opens her suitcase to unpack her travel documents.",
                    "picks up a microphone to announce the weather forecast.",
                    "walks calmly to the library desk to return two novels.",
                    "dives cleanly into the water and begins swimming freestyle.",
                ],
                "gold_idx": 3,
            },
        ],
    },
    {
        "part_id": 3,
        "title": "Part 3: Reading Comprehension — Heritage & Geography",
        "subtitle": "Đọc đoạn văn về Di sản Thiên nhiên Thế giới và trích xuất thông tin (Định tuyến → BERT-SQuAD v1.1)",
        "model_tag": "SQuAD v1.1",
        "passage": (
            "Ha Long Bay is a UNESCO World Heritage Site located in Quang Ninh Province in northern Vietnam. "
            "The bay features thousands of towering limestone karsts and islets of various shapes and sizes "
            "rising dramatically from emerald green waters. According to local legend, the name Ha Long means "
            "'Descending Dragon,' inspired by mythical dragons sent by the heavens to help the Vietnamese people "
            "defend their coastline against invaders. Ha Long Bay was first recognized by UNESCO in 1994 for its "
            "exceptional natural beauty and was later expanded to include the neighboring Cat Ba Archipelago in 2023."
        ),
        "questions": [
            {
                "id": "3.1",
                "type": "squad",
                "question": "In which Vietnamese province is Ha Long Bay located?",
                "accepted_answers": ["Quang Ninh Province", "Quang Ninh"],
            },
            {
                "id": "3.2",
                "type": "squad",
                "question": "What does the name Ha Long mean according to local legend?",
                "accepted_answers": ["Descending Dragon", "'Descending Dragon,'"],
            },
            {
                "id": "3.3",
                "type": "squad",
                "question": "In what year was Ha Long Bay first recognized by UNESCO?",
                "accepted_answers": ["1994"],
            },
            {
                "id": "3.4",
                "type": "squad",
                "question": "Which neighboring archipelago was included when the site expanded in 2023?",
                "accepted_answers": ["Cat Ba Archipelago", "the neighboring Cat Ba Archipelago", "Cat Ba"],
            },
        ],
    },
    {
        "part_id": 4,
        "title": "Part 4: Contextual Reasoning — Campus & Workplace",
        "subtitle": "Suy luận hành động hợp lý trong bối cảnh học tập, nghề nghiệp và biểu diễn (Định tuyến → BERT-SWAG)",
        "model_tag": "SWAG",
        "passage": None,
        "questions": [
            {
                "id": "4.1",
                "type": "swag",
                "sent1": "A software engineer discovers a critical bug right before a product launch and opens the debugger.",
                "sent2": "She",
                "endings": [
                    "inspects the error logs and patches the faulty function.",
                    "buys fresh vegetables at the farmer's market for soup.",
                    "checks her boarding pass at the airport departure gate.",
                    "tunes her violin backstage before the evening recital.",
                ],
                "gold_idx": 0,
            },
            {
                "id": "4.2",
                "type": "swag",
                "sent1": "A group of university students finishes presenting their final project slides in front of the professors.",
                "sent2": "Next, they",
                "endings": [
                    "unpack their camping tents beside a quiet mountain lake.",
                    "thank the committee and answer questions during the Q&A session.",
                    "order appetizers and ask the waiter for the dessert menu.",
                    "stretch their legs on the track before a marathon.",
                ],
                "gold_idx": 1,
            },
            {
                "id": "4.3",
                "type": "swag",
                "sent1": "A doctor enters the examination room holding a stethoscope and greets the nervous patient warmly.",
                "sent2": "He",
                "endings": [
                    "replaces a flat tire beside the highway shoulder.",
                    "reviews the architectural blueprints for a new bridge.",
                    "listens carefully to the patient's heartbeat and checks their breathing.",
                    "hands the cashier a credit card at the bookstore counter.",
                ],
                "gold_idx": 2,
            },
            {
                "id": "4.4",
                "type": "swag",
                "sent1": "The pianist adjusts the bench on the concert stage as the spotlight shines on the grand piano.",
                "sent2": "She",
                "endings": [
                    "checks the oven timer and takes out a tray of cookies.",
                    "fills out a customs declaration form on the airplane.",
                    "plants tomato seedlings neatly in the backyard garden.",
                    "places her fingers gently on the keys and begins playing a sonata.",
                ],
                "gold_idx": 3,
            },
        ],
    },
    {
        "part_id": 5,
        "title": "Part 5: Integrated Challenge — Reading + Next-Event Reasoning",
        "subtitle": "Kết hợp TRỰC TIẾP cả 2 mô hình trên cùng 1 bài đọc: 2 câu trích xuất (SQuAD) + 2 câu suy luận diễn biến (SWAG)",
        "model_tag": "SQuAD v1.1 + SWAG",
        "passage": (
            "On July 20, 1969, NASA's Apollo 11 mission achieved a historic milestone when the lunar module Eagle "
            "landed on the Sea of Tranquility on the Moon. Commander Neil Armstrong and lunar module pilot Buzz Aldrin "
            "descended to the lunar surface while Michael Collins remained in lunar orbit aboard the command module "
            "Columbia. Six hours after landing, Armstrong stepped down the ladder onto the dusty ground and spoke "
            "the famous words, 'That's one small step for a man, one giant leap for mankind.' Together, Armstrong "
            "and Aldrin collected 21.5 kilograms of lunar rock samples before returning safely to Earth."
        ),
        "questions": [
            {
                "id": "5.1",
                "type": "squad",
                "question": "What was the name of the lunar module that landed on the Moon?",
                "accepted_answers": ["Eagle", "the lunar module Eagle"],
            },
            {
                "id": "5.2",
                "type": "squad",
                "question": "How many kilograms of lunar rock samples did Armstrong and Aldrin collect?",
                "accepted_answers": ["21.5 kilograms", "21.5"],
            },
            {
                "id": "5.3",
                "type": "swag",
                "sent1": "After stepping onto the dusty lunar surface from the ladder of the Eagle module, the astronaut looks around the Sea of Tranquility.",
                "sent2": "He",
                "endings": [
                    "plants the mission flag and begins photographing the lunar landscape.",
                    "walks through the airport security line to board a commercial flight.",
                    "orders a cup of espresso at a busy downtown cafe.",
                    "checks his wristwatch while waiting for the subway train.",
                ],
                "gold_idx": 0,
            },
            {
                "id": "5.4",
                "type": "swag",
                "sent1": "Having sealed the 21.5 kilograms of Moon rocks inside the storage containers, the two astronauts climb back up the ladder into the lunar module.",
                "sent2": "Then they",
                "endings": [
                    "check into a seaside hotel and unpack their luggage.",
                    "prepare the spacecraft to lift off and rejoin the command module in orbit.",
                    "drive across the city bridge during the evening rush hour.",
                    "set up a projector to watch a movie in the living room.",
                ],
                "gold_idx": 1,
            },
        ],
    },
]


def get_exam_total_questions() -> int:
    return sum(len(part["questions"]) for part in ENGLISH_EXAM_PARTS)


def solve_english_exam(
    squad_bundle: tuple,
    swag_bundle: tuple,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Run both fine-tuned BERT models live on all 5 parts and compute detailed grading."""
    squad_tok, squad_mod, squad_dev = squad_bundle
    swag_tok, swag_mod, swag_dev = swag_bundle

    total_q = get_exam_total_questions()
    done_q = 0
    t_start = time.perf_counter()

    part_results: List[Dict[str, Any]] = []
    squad_correct = 0
    squad_total = 0
    squad_f1_sum = 0.0
    swag_correct = 0
    swag_total = 0

    for part in ENGLISH_EXAM_PARTS:
        q_results: List[Dict[str, Any]] = []
        part_correct = 0
        passage = part["passage"]

        for q in part["questions"]:
            done_q += 1
            if progress_callback is not None:
                progress_callback(done_q, total_q, f"Part {part['part_id']} — Câu {q['id']} ({q['type'].upper()})")

            if q["type"] == "squad":
                res = predict_squad(q["question"], passage, squad_tok, squad_mod, squad_dev, top_k=2)
                best = res["best_answer"]
                pred_text = best["text"]
                grade = grade_squad_answer(pred_text, q["accepted_answers"])
                is_ok = grade["is_correct"]
                squad_total += 1
                squad_f1_sum += grade["f1"]
                if is_ok:
                    squad_correct += 1
                    part_correct += 1

                q_results.append(
                    {
                        "id": q["id"],
                        "type": "squad",
                        "model_used": "BERT-SQuAD v1.1",
                        "prompt": q["question"],
                        "gold_display": q["accepted_answers"][0],
                        "pred_display": pred_text,
                        "is_correct": is_ok,
                        "exact_match": grade["exact_match"],
                        "f1": grade["f1"],
                        "score_detail": f"EM={grade['exact_match']:.0f} | F1={grade['f1']*100:.0f}% | Logit={best['score']:.2f}",
                        "start_char": best["start_char"],
                        "end_char": best["end_char"],
                        "latency_ms": res["latency_ms"],
                    }
                )
            else:
                res = predict_swag(q["sent1"], q["sent2"], q["endings"], swag_tok, swag_mod, swag_dev)
                pred_idx = res["best_idx"]
                gold_idx = q["gold_idx"]
                is_ok = pred_idx == gold_idx
                swag_total += 1
                if is_ok:
                    swag_correct += 1
                    part_correct += 1

                gold_letter = chr(ord("A") + gold_idx)
                pred_letter = chr(ord("A") + pred_idx)
                q_results.append(
                    {
                        "id": q["id"],
                        "type": "swag",
                        "model_used": "BERT-SWAG",
                        "prompt": f"{q['sent1']} {q['sent2']} ___",
                        "endings": q["endings"],
                        "gold_idx": gold_idx,
                        "pred_idx": pred_idx,
                        "gold_display": f"{gold_letter}. {q['endings'][gold_idx]}",
                        "pred_display": f"{pred_letter}. {q['endings'][pred_idx]}",
                        "is_correct": is_ok,
                        "confidence": res["confidence"],
                        "score_detail": f"Chọn {pred_letter} (Xác suất {res['confidence']*100:.1f}%)",
                        "choices": res["choices"],
                        "latency_ms": res["latency_ms"],
                    }
                )

        part_results.append(
            {
                "part_id": part["part_id"],
                "title": part["title"],
                "subtitle": part["subtitle"],
                "model_tag": part["model_tag"],
                "passage": passage,
                "correct": part_correct,
                "total": len(part["questions"]),
                "questions": q_results,
            }
        )

    total_correct = squad_correct + swag_correct
    total_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "total_correct": total_correct,
        "total_questions": total_q,
        "score_10": (total_correct / total_q) * 10.0 if total_q else 0.0,
        "accuracy_pct": (total_correct / total_q) * 100.0 if total_q else 0.0,
        "squad_correct": squad_correct,
        "squad_total": squad_total,
        "squad_avg_f1_pct": (squad_f1_sum / squad_total * 100.0) if squad_total else 0.0,
        "swag_correct": swag_correct,
        "swag_total": swag_total,
        "total_latency_ms": total_ms,
        "parts": part_results,
    }
