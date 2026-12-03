"""La calibración de SFace con LFW (lab/eval/sface_calibration.py): lectura de pairs.txt, sin datos reales."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.sface_calibration import read_pairs  # noqa: E402


def test_pairs_txt_misma_persona_y_distintas(tmp_path):
    path = tmp_path / "pairs.txt"
    path.write_text("1\t2\nAbel_Pacheco\t1\t4\nAkhmed_Zakayev\t1\t3\n"
                    "Abdel_Madi_Shabneh\t1\tDean_Barker\t1\nAbdel_Madi_Shabneh\t1\tGiancarlo_Fisichella\t1\n",
                    encoding="utf-8")
    same, diff = read_pairs(path)
    assert same == [("Abel_Pacheco/1", "Abel_Pacheco/4"), ("Akhmed_Zakayev/1", "Akhmed_Zakayev/3")]
    assert diff == [("Abdel_Madi_Shabneh/1", "Dean_Barker/1"), ("Abdel_Madi_Shabneh/1", "Giancarlo_Fisichella/1")]
