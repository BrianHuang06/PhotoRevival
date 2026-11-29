"""Preserve frozen evaluator; make a syntax-only corrected evaluation version."""
from pathlib import Path
from photo_revival.training.supervision_lora_trainer import read,write,sha

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/sdxl_supervision_recipe_20261111'
OLD=ROOT/'scripts/evaluation/evaluate_supervision_recipe_20261111.py'
NEW=ROOT/'scripts/evaluation/evaluate_supervision_recipe_20261111_v2.py'


def main():
    assert not NEW.exists() and not (OUT/'evaluation_amendment.json').exists()
    assert not (OUT/'base_evaluation_complete.json').exists()
    text=OLD.read_text(encoding='utf-8')
    old='xs=sorted(set(range(0,wp-511,128))|{wp-512}\n'
    assert text.count(old)==1
    text=text.replace(old,'xs=sorted(set(range(0,wp-511,128))|{wp-512})\n')
    marker="if __name__=='__main__':\n"
    assert text.count(marker)==1
    text=text.replace(marker,marker+"    amendment=read(OUT/'evaluation_amendment.json')\n    assert sha(__file__)==amendment['corrected_evaluator_sha256']\n    assert sha(OUT/'protocol.json')==amendment['protocol_sha256']\n")
    compile(text,str(NEW),'exec')
    NEW.write_text(text,encoding='utf-8')
    write(OUT/'evaluation_amendment.json',dict(date='2026-11-11',reason='Missing closing parenthesis in real_crop x-coordinate enumeration; found by pre-evaluation unit tests',
        original_evaluator=str(OLD),original_evaluator_sha256=sha(OLD),corrected_evaluator=str(NEW),corrected_evaluator_sha256=sha(NEW),
        protocol_sha256=sha(OUT/'protocol.json'),repair_script_sha256=sha(__file__),
        semantic_changes=False,training_changes=False,evaluation_parameter_changes=False,validation_outcomes_seen=False,
        changes=['Close missing parenthesis','Validate corrected evaluator hash at execution entry'],
        frozen_original_preserved=True))


if __name__=='__main__':main()
