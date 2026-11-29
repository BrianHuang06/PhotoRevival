"""User-authorized mainline identity; historical runners do not call this guard."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''): digest.update(chunk)
    return digest.hexdigest()


def check_method_lock(config, *, root=ROOT):
    lock_path = root / 'configs/research_method_lock.json'
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if Path(config.base_model).resolve() != Path(lock['base_model']).resolve():
        raise ValueError('Research method is locked to original SDXL Inpainting + LoRA; base model differs')
    detector_path = root / lock['detector_config']
    digest = hashlib.sha256(detector_path.read_bytes()).hexdigest()
    if digest != lock['detector_config_sha256']:
        raise ValueError('Locked detector configuration changed')
    detector = json.loads(detector_path.read_text(encoding='utf-8'))
    if detector['threshold'] != lock['detector_threshold']:
        raise ValueError('Locked detector threshold changed')
    checkpoint_digest = _sha(detector['checkpoint'])
    if checkpoint_digest != lock['detector_checkpoint_sha256']:
        raise ValueError('Locked detector checkpoint changed')
    audit = json.loads((root / lock['base_audit_reference']).read_text(encoding='utf-8'))['base_file_audit']
    if not audit:
        raise ValueError('Locked base asset audit must not be empty')
    for name, record in audit.items():
        if _sha(name) != record['historical']:
            raise ValueError(f'Locked SDXL base asset changed: {name}')
    return {'method_lock': str(lock_path), 'method_lock_sha256': hashlib.sha256(lock_path.read_bytes()).hexdigest(),
            'base_model': lock['base_model'], 'base_files_verified': len(audit), 'detector_checkpoint_verified': True}
