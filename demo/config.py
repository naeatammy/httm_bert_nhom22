"""Paths, paper benchmarks, and curated demo presets for the BERT Streamlit app."""

from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SST2_ROOT = PROJECT_ROOT / "BERT_SST2_model_and_results"
SQUAD_ROOT = PROJECT_ROOT / "BERT_SQuAD_v1.1_model_and_results"
SWAG_ROOT = PROJECT_ROOT / "BERT_SWAG_model_and_results"
IMPROVED_SST2_ROOT = PROJECT_ROOT / "BERT_SST2_improved_model_and_results"

MODEL_PATHS = {
    "sst2": SST2_ROOT / "final_model",
    "squad": SQUAD_ROOT / "final_model",
    "swag": SWAG_ROOT / "final_model",
    "sst2_improved": IMPROVED_SST2_ROOT / "final_model",
}

RESULTS_PATHS = {
    "sst2": SST2_ROOT / "results",
    "squad": SQUAD_ROOT / "results",
    "swag": SWAG_ROOT / "results",
    "sst2_improved": IMPROVED_SST2_ROOT / "results",
}

PAPER_BENCHMARKS = {
    "sst2_dev_acc": 92.9,
    "sst2_test_acc": 93.5,
    "squad_dev_em": 80.8,
    "squad_dev_f1": 88.5,
    "swag_dev_acc": 81.6,
}

SST2_PRESETS: List[Dict[str, str]] = [
    {
        "title": "Tích cực rõ ràng (Review phim)",
        "text": "A genuinely moving and beautifully acted drama that stays with you long after the credits roll.",
        "note": "Câu đánh giá tích cực điển hình với các từ khóa cảm xúc mạnh.",
    },
    {
        "title": "Tiêu cực rõ ràng (Review phim)",
        "text": "The plot is painfully predictable, the dialogue feels wooden, and the pacing drags on forever.",
        "note": "Câu chê bai rõ ràng về kịch bản, lời thoại và nhịp phim.",
    },
    {
        "title": "Tương phản tinh tế — Tiêu cực",
        "text": "The cinematography is stunning, yet the story is hollow and utterly unengaging.",
        "note": "Mệnh đề đầu khen ngợi, mệnh đề sau đảo chiều bằng 'yet' → kiểm tra hiểu ngữ cảnh hai chiều.",
    },
    {
        "title": "Tương phản tinh tế — Tích cực",
        "text": "Despite a slow and clunky first twenty minutes, the film builds into a gripping and rewarding thriller.",
        "note": "Mở đầu mang sắc thái tiêu cực ('slow and clunky') nhưng kết luận tích cực.",
    },
    {
        "title": "Ngắn gọn & súc tích (Tích cực)",
        "text": "Witty, sharp, and refreshingly original.",
        "note": "Câu rất ngắn tương tự phong cách tập SST-2.",
    },
    {
        "title": "Phủ định nhẹ / Khó (Tiêu cực)",
        "text": "It tries very hard to be clever, but never quite earns its emotional payoff.",
        "note": "Chứa từ 'clever' và 'emotional payoff' mang sắc thái dương nhưng bị phủ định bởi 'never quite'.",
    },
]

# Các ví dụ ĐỐI ĐẦU đã kiểm chứng live trên đúng 2 model trong Demo (BERT gốc seed 100 vs BERT cải tiến seed 100)
COMPARISON_PRESETS: List[Dict[str, Any]] = [
    {
        "title": "⚔️ Đảo chiều #1: Châm biếm bài giảng (BERT gốc SAI → Cải tiến ĐÚNG)",
        "text": "Our teacher certainly knows how to stretch a ten-minute idea into a three-hour nap.",
        "gold_label": "Negative",
        "category": "flip",
        "note": "Châm biếm bài giảng dài dòng gây buồn ngủ. BERT gốc bị đánh lừa bởi 'certainly knows how to' (Positive), còn BERT cải tiến nhận đúng Negative (>81%).",
    },
    {
        "title": "⚔️ Đảo chiều #2: Châm biếm kinh điển — SST-2 Dev (BERT gốc SAI → Cải tiến ĐÚNG)",
        "text": "it has all the excitement of eating oatmeal .",
        "gold_label": "Negative",
        "category": "flip",
        "note": "Mẫu thật từ SST-2 validation ('nhạt nhẽo như ăn cháo yến mạch'). BERT gốc bị lừa bởi từ 'excitement' (Positive 75.8%), BERT cải tiến sửa đúng Negative (73.4%).",
    },
    {
        "title": "⚔️ Đảo chiều #3: Phủ định kép — SST-2 Dev (BERT gốc SAI → Cải tiến ĐÚNG)",
        "text": "but taken as a stylish and energetic one-shot , the queen of the damned can not be said to suck .",
        "gold_label": "Positive",
        "category": "flip",
        "note": "Mẫu thật từ SST-2 validation ('không thể nói là dở'). BERT gốc bị lừa bởi từ 'suck' (Negative 57.7%), BERT cải tiến hiểu đúng phủ định kép (Positive 92.7%).",
    },
    {
        "title": "⚔️ Đảo chiều #4: Tương phản ngắn — SST-2 Dev (BERT gốc SAI → Cải tiến ĐÚNG)",
        "text": "good film , but very glum .",
        "gold_label": "Positive",
        "category": "flip",
        "note": "Mẫu thật từ SST-2 validation ('phim hay, chỉ hơi u ám'). BERT gốc đoán sai Negative (81.2%), BERT cải tiến đoán đúng Positive (86.2%).",
    },
    {
        "title": "⚔️ Đảo chiều #5: Mỉa mai cực khó — BERT gốc SAI vẫn tự tin 98.5%!",
        "text": "rarely has leukemia looked so shimmering and benign .",
        "gold_label": "Negative",
        "category": "flip",
        "note": "Mẫu thật từ SST-2 validation. BERT gốc bị đánh lừa bởi 'shimmering' & 'benign' và sai cực đoan 98.5% Positive; BERT cải tiến sửa đúng Negative (50.3%).",
    },
    {
        "title": "⚔️ Đảo chiều #6: Khen kịch tính bằng từ căng thẳng — SST-2 Dev",
        "text": "drops you into a dizzying , volatile , pressure-cooker of a situation that quickly snowballs out of control , while focusing on the what much more than the why .",
        "gold_label": "Positive",
        "category": "flip",
        "note": "Mẫu thật từ SST-2 validation. BERT gốc bị lừa bởi loạt từ căng thẳng (Negative 98.0%), BERT cải tiến nhận đúng Positive (65.7%).",
    },
    {
        "title": "🎯 Giảm Overconfidence #1: Châm biếm so sánh — SST-2 Dev (-36.7% tự tin sai)",
        "text": "i 'll bet the video game is a lot more fun than the film .",
        "gold_label": "Negative",
        "category": "calibration",
        "note": "Cả 2 mô hình đều bị đánh lừa bởi 'a lot more fun', nhưng BERT gốc tự tin sai tới 99.1%, còn BERT cải tiến hạ xuống 62.4% (giảm mạnh lỗi Calibration).",
    },
    {
        "title": "🎯 Giảm Overconfidence #2: Châm biếm slide bài giảng (-24% tự tin sai)",
        "text": "I love how the professor reads every single word off the slides for two straight hours.",
        "gold_label": "Negative",
        "category": "calibration",
        "note": "Câu châm biếm dùng từ 'I love'. BERT gốc tự tin sai tới 95.3%, trong khi BERT cải tiến thận trọng hơn rõ rệt (71.3%).",
    },
]

SQUAD_PRESETS: List[Dict[str, Any]] = [
    {
        "title": "Super Bowl 50 (Mẫu chuẩn từ SQuAD v1.1 Dev)",
        "context": (
            "Super Bowl 50 was an American football game to determine the champion of the National Football League (NFL) "
            "for the 2015 season. The American Football Conference (AFC) champion Denver Broncos defeated the National "
            "Football Conference (NFC) champion Carolina Panthers 24–10 to earn their third Super Bowl title. The game "
            "was played on February 7, 2016, at Levi's Stadium in the San Francisco Bay Area at Santa Clara, California. "
            "As this was the 50th Super Bowl, the league emphasized the 'golden anniversary' with various gold-themed "
            "initiatives, as well as temporarily suspending the tradition of naming each Super Bowl game with Roman "
            "numerals (under which the game would have been known as 'Super Bowl L'), so that the logo could prominently "
            "feature the Arabic numerals 50."
        ),
        "questions": [
            "Which NFL team represented the AFC at Super Bowl 50?",
            "What was the final score of Super Bowl 50?",
            "What day was the game played on?",
            "What color was used to emphasize the 50th anniversary of the Super Bowl?",
        ],
    },
    {
        "title": "Bài báo gốc BERT (Devlin et al., 2019)",
        "context": (
            "BERT, which stands for Bidirectional Encoder Representations from Transformers, is a language "
            "representation model introduced by researchers at Google AI Language in 2018 and published at NAACL 2019. "
            "Unlike recent unidirectional language models, BERT is designed to pre-train deep bidirectional "
            "representations from unlabeled text by jointly conditioning on both left and right context in all layers. "
            "The BERT-base model consists of 12 Transformer encoder layers, a hidden size of 768, 12 self-attention "
            "heads, and approximately 110 million parameters. During pre-training, BERT optimizes two unsupervised "
            "objectives: Masked Language Modeling (MLM) and Next Sentence Prediction (NSP), using the BooksCorpus and "
            "English Wikipedia."
        ),
        "questions": [
            "What does BERT stand for?",
            "How many parameters does BERT-base have?",
            "What two unsupervised objectives does BERT optimize during pre-training?",
            "Where was BERT published in 2019?",
        ],
    },
    {
        "title": "Alan Turing & Trí tuệ nhân tạo",
        "context": (
            "In 1950, British mathematician and computer scientist Alan Turing published a landmark paper titled "
            "'Computing Machinery and Intelligence' in the journal Mind. In this paper, Turing proposed an experiment "
            "originally called the Imitation Game, now widely known as the Turing Test, to evaluate whether a machine "
            "can exhibit intelligent behavior indistinguishable from that of a human. During World War II, Turing "
            "worked at Bletchley Park, where he played a pivotal role in cracking the intercepted coded messages of "
            "the German Enigma machine."
        ),
        "questions": [
            "What was the Turing Test originally called?",
            "In what journal did Alan Turing publish his 1950 paper?",
            "Where did Alan Turing work during World War II?",
        ],
    },
]

SWAG_PRESETS: List[Dict[str, Any]] = [
    {
        "title": "Tình huống 1: Nấu ăn trong bếp",
        "sent1": "A woman is standing in a bright kitchen holding a sharp knife over a wooden cutting board.",
        "sent2": "She",
        "endings": [
            "carefully slices fresh vegetables into thin pieces for a salad.",
            "launches a rocket ship directly out of the refrigerator.",
            "begins swimming laps across the kitchen ceiling.",
            "drives a school bus through the bedroom wall.",
        ],
        "expected_idx": 0,
    },
    {
        "title": "Tình huống 2: Thi đấu bóng đá",
        "sent1": "On a crowded stadium field, a soccer player sprints past two defenders with the ball at his feet.",
        "sent2": "He",
        "endings": [
            "pulls out a textbook and starts grading math exams on the grass.",
            "kicks the ball powerfully toward the top corner of the net.",
            "takes off his cleats and cooks dinner on the sideline.",
            "turns into a submarine and dives under the bleachers.",
        ],
        "expected_idx": 1,
    },
    {
        "title": "Tình huống 3: Thuyết trình trên giảng đường",
        "sent1": "A university student walks up to the front podium and connects her laptop to the classroom projector.",
        "sent2": "She",
        "endings": [
            "starts fishing for salmon inside the whiteboard.",
            "falls asleep inside the projector lens.",
            "opens her presentation slides and greets the audience.",
            "paints the entire ceiling bright purple with a broom.",
        ],
        "expected_idx": 2,
    },
    {
        "title": "Tình huống 4: Buổi hòa nhạc cổ điển",
        "sent1": "The violinist lifts her bow into position and watches the conductor as the concert hall falls silent.",
        "sent2": "Then she",
        "endings": [
            "throws the violin out the window to hail a taxi.",
            "puts on a welding helmet and fixes a motorcycle.",
            "begins mowing the lawn in front of the orchestra.",
            "draws the bow smoothly across the strings to begin the melody.",
        ],
        "expected_idx": 3,
    },
]
